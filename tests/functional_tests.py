"""
Pruebas FUNCIONALES contra la aplicación desplegada (API real con tus modelos).

Uso:
    python tests/functional_tests.py --url https://xxxx.trycloudflare.com \
        --img-apps dataset/test/Apps/una.png --img-vehiculos dataset/test/Vehiculos/otra.jpg

Genera evidencias en reports/:
    pruebas_funcionales.csv   detalle de cada caso
    pruebas_funcionales.md    tabla lista para pegar en el documento
    metricas_chatbot.json     métricas del chatbot (exactitud, fallback, latencia, éxito de tareas)
"""
import argparse
import csv
import json
import os
import statistics
import time
import uuid

import requests

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (id, descripción, texto, imagen, intención esperada, capa esperada, estado esperado)
CASOS = [
    ("CP01", "Saludo", "Hola, buenos días", None, "saludo", "reactiva", None),
    ("CP02", "Solicitud de vacaciones sin fechas", "Quiero solicitar mis vacaciones", None, "vacaciones", "deliberativa", "esperando_dato"),
    ("CP03", "Completar fechas (memoria)", "del 15/01 al 20/01", None, "vacaciones", "deliberativa", "completado"),
    ("CP04", "Soporte TI con sistema", "No puedo entrar a mi correo", None, "soporte_ti", "deliberativa", "completado"),
    ("CP05", "Soporte TI + captura de app", "Me sale un error en el sistema", "apps", "soporte_ti", "deliberativa", "completado"),
    ("CP06", "Urgencia (regla reactiva)", "Hubo un accidente y hay un herido", None, "incidentes", "reactiva", "completado"),
    ("CP07", "Incidente no urgente", "Quiero reportar una condición insegura en el pasillo", None, "incidentes", None, "completado"),
    ("CP08", "Vehículos", "Necesito un vehículo de la empresa para una visita", None, "vehiculos", "deliberativa", "completado"),
    ("CP09", "Solo imagen de vehículos", "", "vehiculos", "vehiculos", "deliberativa", "completado"),
    ("CP10", "Auditorías", "¿Qué documentos necesito para la auditoría?", None, "auditorias", "deliberativa", "completado"),
    ("CP11", "Consulta general", "¿Cuál es el horario del comedor?", None, "consulta_general", "deliberativa", "completado"),
    ("CP12", "Incoherencia texto-imagen", "No funciona mi correo", "vehiculos", "soporte_ti", "deliberativa", "completado"),
    ("CP13", "Texto sin sentido (fallback)", "asdf qwerty zxcv", None, "no_entendida", "reactiva", None),
    ("CP14", "Despedida", "Muchas gracias", None, "despedida", "reactiva", None),
]

CASOS_ERROR = [
    ("CE01", "Mensaje vacío", "/api/v1/agent", {"data": {"texto": "", "session_id": "err"}}, 400),
    ("CE02", "Archivo que no es imagen", "/api/v1/image", {"files": {"imagen": ("x.png", b"no es imagen", "image/png")}}, 400),
    ("CE03", "Texto mayor a 1000 caracteres", "/api/v1/intent", {"json": {"texto": "a" * 1001}}, 400),
    ("CE04", "Ruta inexistente", "/api/v1/noexiste", {"json": {}}, 404),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--img-apps")
    p.add_argument("--img-vehiculos")
    p.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    args = p.parse_args()
    url = args.url.rstrip("/")
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    imagenes = {"apps": args.img_apps, "vehiculos": args.img_vehiculos}
    sesion = "pruebas-" + uuid.uuid4().hex[:6]
    os.makedirs(os.path.join(RAIZ, "reports"), exist_ok=True)

    filas, latencias = [], []
    for cid, desc, texto, img, intent_esp, capa_esp, estado_esp in CASOS:
        if img and not imagenes[img]:
            filas.append({"id": cid, "caso": desc, "resultado": "OMITIDO (sin imagen)"})
            continue
        files = {"imagen": open(imagenes[img], "rb")} if img else None
        t0 = time.perf_counter()
        r = requests.post(f"{url}/api/v1/agent", data={"texto": texto, "session_id": sesion}, files=files, headers=headers, timeout=60)
        ms = (time.perf_counter() - t0) * 1000
        latencias.append(ms)
        d = r.json()
        ok = (r.status_code == 200 and d.get("intencion") == intent_esp
              and (capa_esp is None or d.get("capa") == capa_esp) and (estado_esp is None or d.get("estado") == estado_esp))
        if cid == "CP12":
            ok = ok and bool(d.get("advertencias"))
        filas.append({
            "id": cid, "caso": desc, "entrada": texto + (f" [+imagen {img}]" if img else ""),
            "esperado": f"{intent_esp} / {capa_esp or '-'} / {estado_esp or '-'}",
            "obtenido": f"{d.get('intencion')} / {d.get('capa')} / {d.get('estado')}",
            "confianza_nlp": (d.get("nlp") or {}).get("confianza", ""),
            "folio": d.get("folio") or "", "latencia_ms": round(ms), "resultado": "PASA" if ok else "FALLA",
            "respuesta": d.get("respuesta", d.get("error", ""))[:160],
        })
        print(f"{cid} {desc:<38} {'PASA' if ok else 'FALLA'}  ({ms:.0f} ms)")

    for cid, desc, ruta, kwargs, esperado in CASOS_ERROR:
        r = requests.post(f"{url}{ruta}", headers=headers, timeout=30, **kwargs)
        ok = r.status_code == esperado
        filas.append({"id": cid, "caso": desc, "esperado": f"HTTP {esperado}", "obtenido": f"HTTP {r.status_code}",
                      "resultado": "PASA" if ok else "FALLA", "respuesta": r.json().get("error", "")})
        print(f"{cid} {desc:<38} {'PASA' if ok else 'FALLA'}")

    # ---- métricas del chatbot -----------------------------------------
    evaluados = [f for f in filas if f["id"].startswith("CP") and f["resultado"] != "OMITIDO (sin imagen)"]
    intent_ok = sum(1 for f in evaluados if f["obtenido"].split(" / ")[0] == f["esperado"].split(" / ")[0])
    tareas = [f for f in evaluados if f["esperado"].endswith("completado")]
    ejecutados = [f for f in filas if not f["resultado"].startswith("OMITIDO")]
    metricas = {
        "casos_ejecutados": len(ejecutados),
        "casos_omitidos": len(filas) - len(ejecutados),
        "casos_aprobados": sum(f["resultado"] == "PASA" for f in ejecutados),
        "tasa_aprobacion": round(sum(f["resultado"] == "PASA" for f in ejecutados) / len(ejecutados), 4),
        "exactitud_intencion_conversacional": round(intent_ok / len(evaluados), 4) if evaluados else None,
        "tasa_exito_tareas": round(sum(f["resultado"] == "PASA" for f in tareas) / len(tareas), 4) if tareas else None,
        "latencia_promedio_ms": round(statistics.mean(latencias), 1) if latencias else None,
        "latencia_max_ms": round(max(latencias), 1) if latencias else None,
    }
    try:
        mon = requests.get(f"{url}/api/v1/metrics", headers=headers, timeout=30).json()["monitoreo"]
        metricas.update({"tasa_fallback_servidor": mon["tasa_fallback"], "confianza_promedio_nlp": mon["confianza_promedio_nlp"]})
    except Exception:
        pass

    columnas = ["id", "caso", "entrada", "esperado", "obtenido", "confianza_nlp", "folio", "latencia_ms", "resultado", "respuesta"]
    with open(os.path.join(RAIZ, "reports", "pruebas_funcionales.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columnas, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)
    with open(os.path.join(RAIZ, "reports", "pruebas_funcionales.md"), "w", encoding="utf-8") as f:
        f.write("| ID | Caso | Esperado | Obtenido | Resultado |\n|---|---|---|---|---|\n")
        for x in filas:
            f.write(f"| {x['id']} | {x['caso']} | {x.get('esperado', '')} | {x.get('obtenido', '')} | {x['resultado']} |\n")
    with open(os.path.join(RAIZ, "reports", "metricas_chatbot.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, ensure_ascii=False, indent=2)

    print("\n" + json.dumps(metricas, ensure_ascii=False, indent=2))
    print("Evidencias guardadas en reports/")


if __name__ == "__main__":
    main()
