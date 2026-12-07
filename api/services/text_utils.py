import re

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import SnowballStemmer
    from nltk.tokenize import word_tokenize

    for paquete in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.download(paquete, quiet=True)
        except Exception:
            pass

    STOP_WORDS = set(stopwords.words("spanish"))
    _stemmer = SnowballStemmer("spanish")

    def _tokenizar(texto):
        try:
            return word_tokenize(texto, language="spanish")
        except LookupError:
            return texto.split()

    def _raiz(palabra):
        return _stemmer.stem(palabra)

    NLTK_DISPONIBLE = True

except ImportError:  # Respaldo para entornos sin NLTK (solo pruebas locales)
    STOP_WORDS = {
        "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
        "un", "para", "con", "no", "una", "su", "al", "lo", "como", "mas", "pero",
        "sus", "le", "ya", "o", "este", "si", "porque", "esta", "entre", "cuando",
        "muy", "sin", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien",
        "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra",
        "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes", "algunos",
        "que", "unos", "yo", "otro", "otras", "otra", "el", "tanto", "esa", "estos",
        "mucho", "quienes", "nada", "muchos", "cual", "poco", "ella", "estar", "es",
    }

    def _tokenizar(texto):
        return texto.split()

    def _raiz(palabra):
        return palabra

    NLTK_DISPONIBLE = False


def limpiar_texto(texto: str) -> str:
    """Normaliza un texto para el clasificador de intenciones."""
    if not isinstance(texto, str):
        texto = "" if texto is None else str(texto)
    texto = texto.lower()
    texto = re.sub(r"[^\w\s]", " ", texto)
    tokens = _tokenizar(texto)
    tokens = [t for t in tokens if t not in STOP_WORDS and not t.isdigit()]
    tokens = [_raiz(t) for t in tokens]
    return " ".join(tokens)
