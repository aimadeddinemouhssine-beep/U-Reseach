"""
U-Research - Agent IA de veille scientifique (EMINES / UM6P) - Fonctionnalités 1 à 4 :
résumé d'une thèse, revue scientifique, revue de littérature, comparaison de plusieurs thèses.

MODE D'EMPLOI (rien à modifier dans ce fichier) :
    1. Lancer ce programme (double-clic sur Lancer.bat, ou : python summarizer.py).
       Au premier lancement, il installe tout seul ce qui manque.
    2. L'interface U-Research s'ouvre dans le navigateur : créez votre compte local
       (première fois). Par défaut, l'IA (Llama 3.2 3B) tourne sur votre ordinateur, sans clé.
    3. Choisissez la fonction, déposez le(s) PDF, cliquez sur « Lancer ».
    4. Le résultat s'affiche et est enregistré dans le dossier « Resultats ».

Moteur d'IA : Llama 3.2 3B sur votre ordinateur (via Ollama, installé automatiquement), sans clé.
"""

import argparse
import importlib
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# Données (clé API, comptes, historique, résultats) : dossier « U-Research » de votre session Windows,
# pour qu'elles ne se perdent pas si le fichier du programme change de place.
DATA_DIR = os.path.join(os.path.expanduser("~"), "U-Research")
try:
    os.makedirs(DATA_DIR, exist_ok=True)
except OSError:
    DATA_DIR = HERE
KEY_FILE = os.path.join(DATA_DIR, "cle_api.txt")
for _name in ("cle_api.txt", "comptes.json", "historique.json"):  # reprise des fichiers de l'ancienne version
    _old, _new = os.path.join(HERE, _name), os.path.join(DATA_DIR, _name)
    try:
        if _old != _new and os.path.isfile(_old) and not os.path.isfile(_new):
            with open(_old, "rb") as _f, open(_new, "wb") as _g:
                _g.write(_f.read())
    except OSError:
        pass


# --------------------------------------------------------------------------
# 0. Installation automatique des bibliothèques manquantes
# --------------------------------------------------------------------------
def ensure_package(import_name: str, pip_name: str | None = None):
    """Importe un module ; s'il manque, l'installe automatiquement avec pip."""
    try:
        return importlib.import_module(import_name)
    except ImportError:
        pip_name = pip_name or import_name
        print(f"Installation de « {pip_name} » (une seule fois)...", file=sys.stderr)
        result = subprocess.run([sys.executable, "-m", "pip", "install", pip_name])
        if result.returncode != 0:
            sys.exit(
                f"Impossible d'installer « {pip_name} ». Vérifiez votre connexion internet "
                f"puis relancez le programme."
            )
        importlib.invalidate_caches()
        return importlib.import_module(import_name)


requests = ensure_package("requests")
pypdf = ensure_package("pypdf")

# --------------------------------------------------------------------------
# Configuration (valeurs par défaut ; on n'a normalement pas à y toucher)
# --------------------------------------------------------------------------
import re
import threading
import json
import time

# Moteur d'IA : uniquement Llama 3.2 3B, sur cet ordinateur (Ollama), sans clé et sans internet.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
LOCAL_MODEL = os.getenv("QWEN_LOCAL_MODEL", "llama3.2:3b")

PROVIDERS = {
    "ollama": {"url": OLLAMA_URL, "models": [LOCAL_MODEL], "discover": None, "chunk": 6000},
}


LOCAL_KEY = "ollama-local"  # « clé » spéciale : on utilise Llama 3.2 3B installé sur cet ordinateur (Ollama)
ENGINE_FILE = os.path.join(DATA_DIR, "moteur.txt")


def get_engine() -> str:
    """Un seul moteur : Llama 3.2 3B sur cet ordinateur."""
    return "local"


LOCAL_MODELS = {"3b": ("llama3.2:3b", "Llama 3.2 3B", "2 Go")}
LOCAL_SIZE_FILE = os.path.join(DATA_DIR, "modele_local.txt")


def local_size() -> str:
    """Un seul modèle : Llama 3.2 3B."""
    return "3b"


def local_model() -> str:
    return os.getenv("QWEN_LOCAL_MODEL") or LOCAL_MODELS[local_size()][0]


def local_label() -> str:
    return LOCAL_MODELS[local_size()][1]


def set_engine(engine: str):
    """Rien à enregistrer : le moteur est toujours Llama 3.2 3B sur le PC."""
    return None


def provider_name(api_key: str) -> str:
    return "ollama"


def provider_config(api_key: str) -> tuple[str, list[str]]:
    """Renvoie (adresse du service, liste de modèles à essayer) selon le type de clé."""
    p = PROVIDERS[provider_name(api_key)]
    base_url = os.getenv("QWEN_BASE_URL", p["url"])
    if os.getenv("QWEN_MODEL"):
        return base_url, [os.getenv("QWEN_MODEL")]
    models = list(p["models"])
    if p["discover"]:  # on demande au service sa liste ACTUELLE de modèles
        models = discover_models(base_url, api_key, p["discover"]) + models
    models = list(p.get("first", [])) + models
    return base_url, list(dict.fromkeys(models))  # sans doublons, ordre conservé


_dead_models: set[str] = set()  # modèles qui ont répondu « indisponible » pendant cette session
_discovered: list[str] | None = None


def discover_models(base_url: str, api_key: str, keep) -> list[str]:
    """Liste des modèles réellement disponibles maintenant (les listes changent souvent)."""
    global _discovered
    if _discovered is not None:
        return _discovered
    try:
        r = requests.get(
            base_url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
        )
        r.raise_for_status()
        found = [m["id"] for m in r.json()["data"] if keep(m["id"])]
        # on évite si possible les modèles spécialisés (code, vision)
        found.sort(reverse=True)  # les versions les plus récentes d'abord
        found.sort(key=lambda i: any(x in i.lower() for x in ("coder", "-vl", "vision")))
        _discovered = found
    except Exception:
        _discovered = []
    return _discovered


def chunk_chars() -> int:
    """Taille d'un morceau envoyé au LLM (plus petite avec les plans gratuits limités)."""
    if os.getenv("QWEN_CHUNK_CHARS"):
        return int(os.getenv("QWEN_CHUNK_CHARS"))
    return PROVIDERS[provider_name(get_api_key())]["chunk"]


MIN_TEXT_CHARS = 200  # en dessous, on considère que le PDF est un scan (sans texte)

SYSTEM_PROMPT = (
    "Tu es un assistant de veille scientifique pour des chercheurs de l'EMINES. "
    "Tu résumes et analyses fidèlement des thèses et articles, sans inventer "
    "d'information absente du texte. Tu écris TOUJOURS en français, même si le document est rédigé en "
    "anglais ou dans une autre langue (tu peux garder entre parenthèses les termes techniques d'origine). "
    "Tu écris directement le résultat final, sans préambule, sans brouillon et sans expliquer ta démarche."
)
FR_REMINDER = "\n\n(Rédige directement le résultat final en français, même si le texte ci-dessus est en anglais : pas de brouillon ni de réflexion à voix haute.)"

FINAL_PROMPT = """Voici le texte (ou les résumés partiels) d'une thèse.
Rédige un résumé structuré en français avec exactement ces rubriques :
1. Problématique
2. Objectifs
3. Méthodologie
4. Principaux résultats
5. Contributions
6. Limites mentionnées
7. Mots-clés (5 à 8)

Si une rubrique n'apparaît pas dans le texte, écris « Non précisé ».

TEXTE :
{text}"""

PARTIAL_PROMPT = """Voici un extrait d'une thèse. Résume-le en français, en 200 mots maximum,
en conservant les éléments importants : problématique, méthodes, données, résultats chiffrés,
conclusions. N'invente rien.

EXTRAIT :
{text}"""


REVIEW_NOTES_PROMPT = """Voici un extrait d'une thèse. Remplis cette FICHE D'EXTRACTION en français, une ligne par
champ, avec UNIQUEMENT ce qui figure dans l'extrait. Si une information est absente, écris « Non précisé ».
Recopie les chiffres, noms et termes techniques exactement comme dans le texte. Ne donne ni note, ni score,
ni jugement chiffré.

Problématique :
Objectifs et hypothèses :
Travaux antérieurs cités et positionnement :
Méthode :
Données (nature et taille) :
Résultats (chiffres exacts) :
Discussion et conclusions :
Limites reconnues par l'auteur :
Clarté de la rédaction (un constat factuel) :

EXTRAIT :
{text}"""

IDENTITY_PROMPT = """Voici le début d'un document (page de garde et premières pages d'une thèse ou d'un article).
Recopie l'identité du document EXACTEMENT comme elle est écrite, sans la reformuler ni la corriger.
Réponds uniquement avec ces 5 lignes :

Titre :
Auteurs :
Établissement :
Année :
Type de document :

Règles : « Titre » = le titre complet de la thèse tel qu'il est écrit sur la page de garde (pas le nom de
l'université, pas « Thèse de doctorat »). « Auteurs » = la ou les personnes qui ont écrit la thèse
(pas le jury, pas les encadrants ; les directeurs de thèse ne sont pas des auteurs). « Établissement » =
université, école ou laboratoire. « Année » = année de soutenance ou de publication. « Type de document » =
thèse de doctorat, mémoire de master, article, etc. Si une information est vraiment absente, écris « Non précisé ».

DÉBUT DU DOCUMENT :
{text}"""

REVIEW_FINAL_PROMPT = """Voici le texte (ou les fiches d'extraction) d'une thèse ou d'un article.
Rédige sa REVUE SCIENTIFIQUE qualitative, en français, comme le ferait un relecteur attentif.
Tu analyses le document sans donner d'ordres à la personne qui lit et sans t'adresser aux auteurs
(jamais « vous devez », « je dois »). Parle à la troisième personne (« l'étude », « les auteurs »).

INTERDIT : aucune note, aucun score, aucune étoile, aucun pourcentage d'évaluation, aucun classement,
aucune moyenne, aucun « N/5 », « /10 » ou « /20 ». Tu décris et tu justifies, tu ne notes pas.

La fiche d'identité (titre, auteurs, établissement, année) est ajoutée automatiquement par le programme :
NE L'ÉCRIS PAS et ne répète nulle part le titre, les auteurs, l'établissement ou l'année.
Commence directement par « 2. Synthèse » et utilise exactement ces titres :

2. Synthèse (5 lignes maximum)
3. Analyse critique
Un paragraphe de 2 à 3 phrases pour chacun de ces aspects, avec à chaque fois la preuve tirée du texte
(un chiffre, un nom de méthode, une courte expression recopiée) :
- Pertinence et originalité du sujet
- Problématique et objectifs
- État de l'art
- Méthodologie et données
- Résultats
- Rédaction et structure
4. Points forts (3 à 5, factuels, chacun appuyé sur un élément du texte)
5. Points faibles et limites (3 à 5, factuels, chacun appuyé sur un élément du texte)
6. Pistes d'amélioration (3 à 5 phrases impersonnelles, par exemple « Une validation sur un autre
jeu de données renforcerait les conclusions. »)
7. Conclusion (une phrase neutre qui résume l'essentiel, sans note ni appréciation globale chiffrée)

Règles de précision : n'utilise que ce qui figure dans le texte ; si une information est absente, écris
« Non précisé » plutôt que de deviner ; ne cite que des travaux mentionnés dans le texte ; recopie les
chiffres tels quels et n'en invente aucun ; ne mélange pas les informations de deux passages différents.

TEXTE :
{text}"""


_GRADE_TOKEN = re.compile(r"(?:(?<=:)|(?<=\()|(?<=—)|(?<=–)|(?<=\bnote ))\s*\d+(?:[.,]\d+)?\s*/\s*(?:5|10|20|100)\b(?!\s*/\s*\d)\)?\s*[—–:-]?\s*", re.I)


def score_review(text: str) -> str:
    """Aucune note globale n'est calculée : l'agent ne note rien."""
    return ""


def strip_grades(text: str) -> str:
    """Filet de sécurité : retire toute note (« 4/5 », « note globale », étoiles, « N/A ») qui aurait échappé au modèle."""
    out = []
    for line in text.splitlines():
        if re.search(r"note globale|moyenne des crit|évaluation chiffrée|evaluation chiffree", line, re.I):
            continue
        line = re.sub(r"\(\s*\d+(?:[.,]\d+)?\s*/\s*(?:5|10|20|100)\s*\)", "", line)
        line = _GRADE_TOKEN.sub(" ", line)
        line = re.sub(r"[★☆⭐]+", "", line)
        if re.fullmatch(r"\W*(?:note|score|total)\s*:?\s*", line, re.I):
            continue
        line = re.sub(r"(:\s*)N/A\s*[—–-]?\s*", r"\1", line)
        out.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


LIT_NOTES_PROMPT = """Voici un extrait d'une thèse. Prends des notes en français (250 mots maximum)
pour préparer une REVUE DE LITTÉRATURE. Relève uniquement ce qui figure dans l'extrait : les
travaux, auteurs, années et courants théoriques cités, ce que chacun apporte, les définitions
et concepts utilisés, les points d'accord ou de désaccord entre travaux, et les manques
(lacunes) que l'auteur identifie. N'invente aucun auteur, aucune année, aucune référence.

EXTRAIT :
{text}"""

LIT_FINAL_PROMPT = """Voici le texte (ou les notes de lecture) d'une thèse.
Rédige une REVUE DE LITTÉRATURE sur le sujet de cette thèse, en français, dans un style académique
clair, en paragraphes rédigés (800 à 1200 mots), à partir UNIQUEMENT des travaux et courants
cités dans le texte, avec ces titres :

1. Introduction (sujet et enjeux)
2. Concepts et définitions clés
3. Principaux courants et travaux, regroupés par thème
4. Comparaison : points de convergence et de divergence
5. Lacunes et questions ouvertes
6. Conclusion et pistes de recherche

Règles : cite un auteur ou une année seulement s'ils figurent dans le texte ; n'invente aucune
référence ; si le texte cite peu de travaux, dis-le clairement ; écris « Non précisé » quand
l'information manque. Termine par la liste des références effectivement citées dans le texte.

TEXTE :
{text}"""


FICHE_PROMPT = """Voici le texte (ou des notes) d'une thèse. Remplis sa FICHE en français : une ligne par champ,
30 mots maximum par champ, avec UNIQUEMENT ce qui figure dans le texte (écris « Non précisé » si l'information
est absente). Respecte exactement ces intitulés, sans rien ajouter avant ni après :

Sujet :
Problématique :
Méthode :
Données :
Résultats :
Limites :
Mots-clés : (5 à 8 mots séparés par des virgules)

TEXTE :
{text}"""

COMPARE_PROMPT = """Voici les fiches de {n} thèses (le tableau comparatif est déjà établi, ne le refais pas).
Rédige en français une courte ANALYSE COMPARATIVE (250 mots maximum) en trois rubriques, avec des puces
courtes, et exactement ces titres :

Points communs
Différences principales
Complémentarités ou contradictions

Règles : n'utilise que les informations des fiches ; n'invente rien ; si les thèses traitent de sujets
très différents, dis-le clairement au lieu de forcer des points communs ; désigne chaque thèse par son
nom tel qu'il apparaît dans les fiches ; aucune note, aucun classement.

FICHES :
{fiches}"""

SUJET_PROMPT = """Voici le début d'une thèse (page de garde, résumé, introduction).
Écris UNE phrase précise (40 mots maximum) qui dit de quoi parle la thèse : l'objet étudié, le contexte
ou le terrain, et le but. Appuie-toi sur le titre et le résumé. Utilise les termes techniques du texte,
sans être vague (évite « étude de », « analyse de » seuls). Commence par « Étude de », « Conception de »,
« Modélisation de », « Évaluation de »... suivi de l'objet précis. N'invente rien.

DÉBUT DE LA THÈSE :
{text}

Réponds uniquement avec la phrase."""

LIMITES_PROMPT = """Voici des passages d'une thèse où l'auteur parle des limites, des perspectives ou des difficultés.
Résume en UNE à DEUX phrases (45 mots maximum) les limites que l'auteur RECONNAÎT explicitement
(données restreintes, hypothèses simplificatrices, cas d'étude unique, méthode non généralisée...).
Si les passages ne donnent aucune limite claire, réponds exactement : Non mentionnées explicitement par l'auteur.
N'invente aucune limite.

PASSAGES :
{text}

Réponds uniquement avec le résumé des limites."""

FICHE_FIELDS = [("Sujet", "Sujet"), ("Problématique", "Problématique"), ("Méthode", "Méthodologie"),
                ("Données", "Données"), ("Résultats", "Résultats principaux"), ("Limites", "Limites"),
                ("Mots-clés", "Mots-clés")]

MAX_THESES = 6  # au-delà, la comparaison dépasserait les limites du plan gratuit

# --------------------------------------------------------------------------
# 1. Pas de clé API : Llama 3.2 3B tourne sur cet ordinateur (Ollama)
# --------------------------------------------------------------------------
def get_api_key() -> str:
    return LOCAL_KEY


def describe_key(key: str) -> str:
    return local_label() + " sur cet ordinateur (Ollama)"


def forget_api_key():
    """Plus de clé à effacer (conservé pour compatibilité)."""
    return None

# --------------------------------------------------------------------------
# 2. Obtenir le texte de la thèse (deux sources possibles)
# --------------------------------------------------------------------------
def choose_pdf_file() -> str | None:
    """Ouvre la fenêtre de l'explorateur de fichiers pour choisir un PDF.

    Si la fenêtre est impossible (pas d'écran, tkinter absent),
    on demande le chemin dans le terminal.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        start_dir = os.path.join(os.path.expanduser("~"), "Documents")
        if not os.path.isdir(start_dir):
            start_dir = os.path.expanduser("~")
        path = filedialog.askopenfilename(
            title="Choisir le PDF de la thèse",
            initialdir=start_dir,
            filetypes=[("Fichiers PDF", "*.pdf")],
        )
        root.destroy()
        return path or None
    except Exception:
        path = input("Chemin du fichier PDF : ").strip().strip('"')
        return path or None


def choose_pdf_files() -> list[str]:
    """Choisit 2 à 6 PDF, UN PAR UN : après chaque choix, le programme demande s'il faut en ajouter un autre
    (on peut aussi en sélectionner plusieurs d'un coup avec Ctrl + clic)."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        folder = os.path.join(os.path.expanduser("~"), "Documents")
        if not os.path.isdir(folder):
            folder = os.path.expanduser("~")
        paths: list[str] = []
        while len(paths) < MAX_THESES:
            new = filedialog.askopenfilenames(
                parent=root,
                title=f"Choisir la thèse n°{len(paths) + 1} (PDF)",
                initialdir=folder,
                filetypes=[("Fichiers PDF", "*.pdf")],
            )
            if not new:  # fenêtre fermée ou « Annuler »
                break
            paths += [p for p in new if p not in paths]
            folder = os.path.dirname(paths[-1])  # on reste dans le même dossier
            if len(paths) >= 2 and not messagebox.askyesno(
                "Comparer des thèses",
                f"{len(paths)} thèses choisies.\n\nVoulez-vous en ajouter une autre ?",
                parent=root,
            ):
                break
        root.destroy()
        return paths
    except Exception:
        raw = input("Chemins des PDF, séparés par un point-virgule ( ; ) : ")
        return [p.strip().strip('"') for p in raw.split(";") if p.strip()]


OCR_MIN_CHARS_PER_PAGE = 100  # en dessous, la page est considérée comme une image (scan)
_ocr_engine = None  # moteur OCR chargé une seule fois
_text_cache: dict = {}  # (chemin, taille, date) -> texte déjà extrait (évite de refaire l'OCR)


def _find_tesseract() -> str | None:
    """Tesseract (meilleur OCR pour le français) s'il est installé sur l'ordinateur."""
    import shutil
    found = shutil.which("tesseract")
    if found:
        return found
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
              os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe")):
        if os.path.isfile(p):
            return p
    return None


def _make_tesseract_engine(exe: str):
    import tempfile
    langs = subprocess.run([exe, "--list-langs"], capture_output=True, text=True).stdout.split()
    lang = "fra+eng" if "fra" in langs and "eng" in langs else ("fra" if "fra" in langs else "eng")

    def run(image) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            png = os.path.join(tmp, "page.png")
            image.convert("L").save(png)
            res = subprocess.run([exe, png, "stdout", "-l", lang, "--psm", "3"], capture_output=True)
            return res.stdout.decode("utf-8", errors="replace")

    return run


def _make_rapidocr_engine():
    """OCR installable automatiquement (pip) : aucun programme à installer à la main."""
    ensure_package("onnxruntime")
    try:
        import rapidocr  # version récente
    except ImportError:
        ensure_package("rapidocr")
        import rapidocr
    engine = None
    try:  # on essaie d'abord le modèle « langues latines » (accents français)
        engine = rapidocr.RapidOCR(params={"Rec.lang_type": rapidocr.LangRec.LATIN,
                                            "Rec.ocr_version": rapidocr.OCRVersion.PPOCRV5})
    except Exception:
        try:
            engine = rapidocr.RapidOCR(params={"Rec.lang_type": rapidocr.LangRec.LATIN})
        except Exception:
            engine = rapidocr.RapidOCR()

    def run(image) -> str:
        import numpy as np
        out = engine(np.array(image.convert("RGB")))
        if isinstance(out, tuple):  # ancienne version : (résultats, durée)
            return "\n".join(r[1] for r in (out[0] or []))
        return "\n".join(getattr(out, "txts", None) or [])

    return run


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        exe = _find_tesseract()
        if exe:
            print("OCR : utilisation de Tesseract.", file=sys.stderr)
            _ocr_engine = _make_tesseract_engine(exe)
        else:
            print("OCR : préparation du lecteur de texte (première fois : téléchargement, quelques minutes)...",
                  file=sys.stderr)
            try:
                _ocr_engine = _make_rapidocr_engine()
            except (Exception, SystemExit) as e:
                raise RuntimeError(
                    "La lecture automatique des scans (OCR) n'a pas pu être préparée"
                    + (f" ({e})" if str(e) else "")
                    + ". Vérifiez votre connexion internet puis relancez. Si cela recommence, installez "
                    "Tesseract (gratuit) : https://github.com/UB-Mannheim/tesseract/wiki"
                ) from None
    return _ocr_engine


def ocr_pages(pdf_path: str, page_numbers: list[int]) -> dict[int, str]:
    """Lit par OCR les pages demandées (numéros à partir de 0) et renvoie leur texte."""
    pdfium = ensure_package("pypdfium2")
    run = _get_ocr_engine()
    doc = pdfium.PdfDocument(pdf_path)
    texts = {}
    try:
        for k, n in enumerate(page_numbers, 1):
            print(f"  lecture OCR : page {k}/{len(page_numbers)}", file=sys.stderr)
            image = doc[n].render(scale=200 / 72).to_pil()
            texts[n] = run(image).strip()
    finally:
        doc.close()
    return texts


def extract_text_from_pdf(pdf_path: str) -> str:
    """Source A : PDF fourni par l'utilisateur (lecture directe, ou OCR automatique si c'est un scan)."""
    st = os.stat(pdf_path)
    cache_key = (os.path.abspath(pdf_path), st.st_size, st.st_mtime)
    if cache_key in _text_cache:
        return _text_cache[cache_key]
    reader = pypdf.PdfReader(pdf_path)
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n\n".join(pages).strip()
    todo = [i for i, t in enumerate(pages) if len(t) < OCR_MIN_CHARS_PER_PAGE]  # pages sans texte (images)
    if len(text) < MIN_TEXT_CHARS or len(todo) > 0.3 * len(pages):  # scan complet, ou beaucoup de pages-images
        if todo:
            print(f"Ce PDF est un scan (ou en contient) : lecture automatique de {len(todo)} page(s) par OCR. "
                  f"Cela peut prendre quelques minutes...", file=sys.stderr)
            for i, t in ocr_pages(pdf_path, todo).items():
                pages[i] = t
            text = "\n\n".join(p for p in pages if p).strip()
    if len(text) < MIN_TEXT_CHARS:
        raise ValueError(
            "Impossible de lire le texte de ce PDF, même avec l'OCR (scan trop flou, page vide ou protégée ?). "
            "Essayez avec un scan de meilleure qualité."
        )
    _text_cache[cache_key] = text
    return text


def fetch_thesis_from_database(thesis_id: str) -> str:
    """Source B : thèse trouvée dans la base de données EMINES.

    >>> À COMPLÉTER quand l'API des sites de thèses sera fournie. <<<
    Cette fonction doit renvoyer le TEXTE de la thèse. Deux cas possibles :
      - l'API renvoie le texte directement -> le renvoyer tel quel ;
      - l'API renvoie un lien/fichier PDF -> le télécharger puis appeler
        extract_text_from_pdf(chemin_local).
    """
    raise NotImplementedError(
        "L'API de la base de données n'est pas encore branchée "
        "(fetch_thesis_from_database dans summarizer.py)."
    )

# --------------------------------------------------------------------------
# 3. Appel au modèle Llama 3.2 3B (Ollama)
# --------------------------------------------------------------------------
# ---- Llama 3.2 3B local (Ollama) -------------------------------------------------
_local_session = None


def _local_http():
    global _local_session
    if _local_session is None:
        _local_session = requests.Session()
        _local_session.trust_env = False  # jamais de proxy pour l'ordinateur lui-même
    return _local_session


def _ollama_exe() -> str | None:
    import shutil
    found = shutil.which("ollama")
    if found:
        return found
    for p in (os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
              r"C:\Program Files\Ollama\ollama.exe", "/usr/local/bin/ollama", "/usr/bin/ollama",
              "/opt/homebrew/bin/ollama"):
        if os.path.isfile(p):
            return p
    return None


def _ollama_models() -> list[str] | None:
    """Liste des modèles installés, ou None si Ollama ne répond pas."""
    try:
        r = _local_http().get(OLLAMA_URL + "/api/tags", timeout=3)
        return [m.get("name", "") for m in r.json().get("models", [])] if r.ok else None
    except Exception:
        return None


def ensure_local_model(report=None):
    """Fait tout le nécessaire : démarre Ollama, télécharge Llama 3.2 3B (une seule fois, environ 2 Go). report(message, pct)."""
    say = report or (lambda msg, pct=None: print(msg, file=sys.stderr))
    models = _ollama_models()
    if models is None:
        exe = _ollama_exe()
        if not exe:
            raise RuntimeError("Ollama n'est pas installé sur cet ordinateur. Installez-le (https://ollama.com/download), "
                               "puis rechoisissez le moteur « sur mon PC » dans le menu de votre nom (en bas à gauche) > « Moteur d'IA et clé API ».")
        say("Démarrage d'Ollama...", None)
        flags = 0x08000000 if os.name == "nt" else 0  # pas de fenêtre noire
        env = dict(os.environ, OLLAMA_FLASH_ATTENTION="1", OLLAMA_NUM_PARALLEL="1", OLLAMA_KEEP_ALIVE="30m")  # réglages de vitesse
        subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags, env=env)
        for _ in range(60):
            time.sleep(0.5)
            models = _ollama_models()
            if models is not None:
                break
        if models is None:
            raise RuntimeError("Ollama n'a pas démarré. Ouvrez l'application « Ollama » depuis le menu Démarrer, "
                               "attendez quelques secondes puis réessayez.")
    have = {m for m in models} | {m.split(":latest")[0] for m in models}
    model, label, weight = local_model(), local_label(), LOCAL_MODELS[local_size()][2]
    if model not in have:
        say(f"Téléchargement de {label} (environ {weight}, une seule fois)...", 0)
        last = -10
        with _local_http().post(OLLAMA_URL + "/api/pull", json={"model": model, "name": model, "stream": True},
                                stream=True, timeout=(10, 1800)) as r:
            if not r.ok:
                raise RuntimeError(f"Téléchargement impossible ({r.status_code}) : {r.text[:200]}")
            for line in r.iter_lines(chunk_size=1):
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if d.get("error"):
                    raise RuntimeError(f"Téléchargement de {label} impossible : " + str(d["error"])
                                       + " (vérifiez votre connexion internet et l'espace libre sur le disque : 5 Go minimum).")
                st = str(d.get("status", ""))
                if d.get("total") and d.get("completed") is not None and d["total"] > 100_000_000:   # le gros fichier du modèle seulement
                    pct = min(99, int(100 * d["completed"] / d["total"]))
                    if pct >= last + 2:
                        last = pct
                        say(f"Téléchargement de {label} : {pct} %", pct)
                elif "verifying" in st:
                    say("Téléchargement terminé. Vérification du fichier (quelques instants, ne fermez pas la fenêtre)...", 99)
                elif "writing manifest" in st or st == "success":
                    say("Enregistrement du modèle...", 99)
    if report is not None:
        _warm_up(model, label, say)
    say(label + " est prêt.", 100)


def _warm_up(model: str, label: str, say):
    """Charge le modèle en mémoire (quelques secondes à 1 minute la première fois) en affichant le temps écoulé : sinon l'écran semble bloqué."""
    try:
        r = _local_http().get(OLLAMA_URL + "/api/ps", timeout=3)
        if r.ok and any(m.get("name", "").split(":latest")[0] == model or m.get("model", "") == model for m in r.json().get("models", [])):
            return   # déjà chargé
    except Exception:
        pass
    done, out = threading.Event(), {}

    def load():
        try:
            resp = _local_http().post(OLLAMA_URL + "/api/generate", json={"model": model, "prompt": "", "stream": False, "keep_alive": "30m"},
                                      timeout=(10, 1500))
            out["err"] = None if resp.ok else (resp.text[:300] or f"erreur {resp.status_code}")
            if resp.ok:
                try:
                    out["err"] = resp.json().get("error") or None
                except ValueError:
                    pass
        except Exception as e:
            out["err"] = str(e)[:200]
        finally:
            done.set()

    threading.Thread(target=load, daemon=True).start()
    t0 = time.time()
    while not done.wait(3):
        say(f"Chargement de {label} en mémoire ({int(time.time() - t0)} s) : quelques secondes à 1 minute la première fois, ensuite c'est rapide...", 99)
        if CANCEL.is_set():
            break
    if out.get("err"):
        raise RuntimeError(f"{label} n'a pas pu être chargé en mémoire : {out['err']}. Fermez les autres programmes (navigateur, Excel...) "
                           "pour libérer de la mémoire (il faut environ 4 Go libres), puis réessayez.")


PERF = {"tps": 0.0, "gpu": None, "card": ""}  # vitesse mesurée (mots/s) et part du modèle placée sur la carte graphique (%)
class _ScopedCancel:
    """Un drapeau d'arrêt PAR fonction (analyse de documents, chaque discussion...) : arrêter l'une n'arrête jamais les autres.
    Chaque fil de travail déclare sa fonction avec use(« nom »)."""

    def __init__(self):
        self._lock, self._ev, self._tl = threading.Lock(), {}, threading.local()

    def _get(self, name):
        with self._lock:
            return self._ev.setdefault(name, threading.Event())

    def use(self, name: str):
        self._tl.name = name
        self._get(name).clear()

    def _cur(self):
        return self._get(getattr(self._tl, "name", "autre"))

    def is_set(self):
        return self._cur().is_set()

    def clear(self):
        self._cur().clear()

    def set(self, name: str = "job"):
        self._get(name).set()


CANCEL = _ScopedCancel()  # posé par les boutons « Arrêter » de l'interface
_REASON_START = re.compile(r"^\s*(?:(?:okay|ok|alright|hmm)[,.]?\s+(?:let'?s|let me|i need|i have to|the user|so\b|first)|"
                           r"let me\b|let's\b|the user (?:wants|asked|is asking|provided|says|has))", re.I)


def _check_cancel():
    if CANCEL.is_set():
        raise RuntimeError("Analyse arrêtée à votre demande.")


def clean_reasoning(text: str) -> str:
    """Retire la « réflexion » du modèle (balises <think>, y compris quand la balise ouvrante manque)."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S).strip()


def looks_like_reasoning(text: str) -> bool:
    """Llama 3.2 n'a pas de mode « réflexion » : on écarte seulement un éventuel brouillon en anglais."""
    if _REASON_START.match(text[:300]):
        return True
    low = text.lower()
    return len(text) > 600 and sum(low.count(k) for k in ("the user", "i need to", "let me check", "wait,",
                                                          "let's see", "the text mentions", "the user says")) >= 4


def _stream_ollama(url: str, payload: dict, raw: bool):
    """Lit la réponse au fil de l'eau : permet d'arrêter tout de suite si le modèle écrit son brouillon,
    d'afficher l'avancement et de répondre au bouton « Arrêter ». Retourne (ok, texte, brouillon_détecté, erreur)."""
    text, checked, last_log, t0 = "", False, time.time(), time.time()
    with _local_http().post(url, json=payload, stream=True, timeout=(10, 1800)) as r:
        if not r.ok:
            return False, "", False, f"erreur {r.status_code} : {r.text[:200]}"
        for line in r.iter_lines(chunk_size=64):
            _check_cancel()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("error"):
                return False, "", False, str(d["error"])[:200]
            if d.get("done") and d.get("eval_count") and d.get("eval_duration"):
                PERF["tps"] = round(d["eval_count"] / (d["eval_duration"] / 1e9), 1)  # jetons par seconde
            text += d.get("response", "") if raw else (d.get("message") or {}).get("content", "")
            if not checked and len(text) >= 250:
                checked = True
                head = text.lstrip()
                if looks_like_reasoning(clean_reasoning(text)) or (head.startswith("<think>") and "</think>" not in text and len(text) > 400):
                    return True, text, True, ""  # brouillon : inutile d'attendre la fin
            if time.time() - last_log > 20:
                last_log = time.time()
                print(f"  rédaction en cours : {len(text.split())} mots, {time.time() - t0:.0f} s...", file=sys.stderr)
    return True, text, False, ""


def _detect_card() -> str:
    """Nom et mémoire de la carte graphique NVIDIA, si elle existe (« » sinon)."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=8,
                           creationflags=0x08000000 if os.name == "nt" else 0)
        return r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ""
    except Exception:
        return ""


def _measure_gpu():
    """Regarde si Ollama a mis le modèle sur la carte graphique (rapide) ou sur le processeur (lent)."""
    if not PERF["card"]:
        PERF["card"] = _detect_card() or "aucune"
    try:
        r = _local_http().get(OLLAMA_URL + "/api/ps", timeout=3)
        for m in (r.json().get("models", []) if r.ok else []):
            if m.get("size"):
                PERF["gpu"] = int(100 * (m.get("size_vram") or 0) / m["size"])
                return
    except Exception:
        pass


def _call_ollama(user_prompt: str, messages: list | None, system: str | None, retries: int = 4,
                 max_tokens: int | None = None) -> str:
    ensure_local_model()
    sys_text = system or SYSTEM_PROMPT
    msgs = [dict(m) for m in (messages or [{"role": "user", "content": user_prompt}])]
    opts = {"num_ctx": 8192, "temperature": 0.2, "top_p": 0.8, "top_k": 20, "repeat_penalty": 1.05, "num_predict": max_tokens or 1400}
    last = None
    for attempt in range(1, retries + 1):
        _check_cancel()
        try:
            t0 = time.time()
            ok, text, draft, err = _stream_ollama(OLLAMA_URL + "/api/chat", {
                "model": local_model(), "keep_alive": "30m",  # le modèle reste chargé en mémoire entre deux demandes
                "messages": [{"role": "system", "content": sys_text}] + msgs, "stream": True,
                "options": opts}, False)
            if not ok:
                last = err
            else:
                text = clean_reasoning(text)
                if draft or (text and looks_like_reasoning(text)):
                    last = "le modèle a répondu par son raisonnement interne au lieu du résultat"
                    continue
                if text:
                    _measure_gpu()
                    print(f"  réponse de {local_label()} : {len(text.split())} mots en {time.time() - t0:.0f} s", file=sys.stderr)
                    return text
                last = "réponse vide"
        except requests.RequestException as e:
            last = str(e)
            ensure_local_model()  # Ollama s'est peut-être arrêté : on le relance
        time.sleep(2)
    raise RuntimeError(local_label() + " local n'a pas donné de réponse exploitable (" + str(last) + "). Essayez de "
                       "fermer les programmes lourds (navigateur, etc.), puis réessayez.")


def call_qwen(user_prompt: str = "", retries: int = 8, messages: list | None = None,
              system: str | None = None, max_tokens: int | None = None) -> str:
    api_key = get_api_key()
    if not messages:
        user_prompt = user_prompt + FR_REMINDER
    return _call_ollama(user_prompt, messages, system, max_tokens=max_tokens)


def _server_message(resp) -> str:
    """Extrait le message d'erreur renvoyé par le serveur (pour comprendre le problème)."""
    try:
        err = resp.json().get("error", {})
        return str(err.get("message") or err)[:300]
    except Exception:
        return resp.text[:300]

# --------------------------------------------------------------------------
# 4. Résumé (avec découpage pour les longues thèses)
# --------------------------------------------------------------------------
def split_text(text: str, max_chars: int) -> list[str]:
    """Découpe en morceaux d'au plus max_chars, en coupant aux fins de paragraphes."""
    chunks, current = [], ""
    for para in text.split("\n"):
        while len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:max_chars])
            para = para[max_chars:]
        if len(current) + len(para) + 1 > max_chars and current:
            chunks.append(current)
            current = ""
        current += para + "\n"
    if current.strip():
        chunks.append(current)
    return chunks


FULL_MODE = False  # True = lire la thèse en entier (beaucoup plus long) ; False = analyse rapide
FAST_CHUNKS = int(os.getenv("QWEN_FAST_CHUNKS", "5") or 5)  # nombre de passages lus en analyse rapide
_fast_info: list = []  # (passages lus, passages au total) quand une sélection a été faite

_KEYWORDS = {
    "resume": ["resume", "abstract", "introduction", "problematique", "objectif", "methodolog", "methode",
               "resultat", "discussion", "conclusion", "contribution", "limite", "perspective", "hypothese"],
    "litterature": ["etat de l'art", "revue de la litterature", "litterature", "et al", "selon", "auteurs",
                    "travaux", "etude de", "cadre theorique", "bibliographie", "references"],
}
_KEYWORDS["revue"] = _KEYWORDS["resume"] + ["limite", "validite", "echantillon", "donnees", "modele", "simulation"]


def _plain(text: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


def strip_references(text: str) -> str:
    """Retire la bibliographie finale (inutile pour résumer, et elle consomme beaucoup de temps)."""
    cut = None
    for m in re.finditer(r"\n[ \t]*(bibliographie|r[ée]f[ée]rences( bibliographiques)?|references|bibliography)[ \t]*\n",
                         text, flags=re.I):
        if m.start() > 0.6 * len(text):
            cut = m.start()
    return text[:cut] if cut else text


def select_chunks(text: str, kind: str) -> list[str]:
    """Analyse rapide : début + fin + les passages les plus riches (méthode, résultats, conclusion...)."""
    max_chars = chunk_chars()
    if kind != "litterature":
        text = strip_references(text)
    chunks = split_text(text, max_chars)
    n_keep = min(FAST_CHUNKS, 4) if get_engine() == "local" else FAST_CHUNKS
    if FULL_MODE or len(chunks) <= n_keep:
        return chunks
    words = _KEYWORDS.get(kind, _KEYWORDS["resume"])
    scores = []
    for i, c in enumerate(chunks[1:-1], 1):
        p = _plain(c)
        scores.append((sum(p.count(w) for w in words) / max(len(c), 1), -i, i))
    best = [i for _, _, i in sorted(scores, reverse=True)[: max(n_keep - 2, 0)]]
    picked = sorted({0, len(chunks) - 1, *best})
    _fast_info.append((len(picked), len(chunks)))
    print(f"Analyse rapide : {len(picked)} passages clés lus sur {len(chunks)} "
          f"(pour tout lire, demandez l'analyse complète).", file=sys.stderr)
    return [chunks[i] for i in picked]


def _fast_note() -> str:
    """Phrase ajoutée en bas du résultat quand seule une partie du texte a été lue."""
    if not _fast_info:
        return ""
    used, total = _fast_info[-1]
    _fast_info.clear()
    return (f"\n\n---\nAnalyse rapide : {used} passages clés ont été lus sur {total} (début, fin et parties les plus "
            f"riches en méthode, résultats et conclusions). Pour une lecture intégrale, plus longue, cochez "
            f"« Analyse complète » ou écrivez « revue complète ».")


def summarize_text(text: str, partial_prompt: str = PARTIAL_PROMPT,
                   final_prompt: str = FINAL_PROMPT, _depth: int = 0, kind: str = "resume") -> str:
    """Texte court : un seul appel. Texte long : notes sur chaque morceau, puis synthèse finale."""
    max_chars = chunk_chars()
    chunks = select_chunks(text, kind) if _depth == 0 else split_text(text, max_chars)
    if len(chunks) == 1:
        return call_qwen(final_prompt.format(text=chunks[0]))
    if get_engine() == "local" and not FULL_MODE and _depth == 0:
        # Modèle sur l'ordinateur : UN SEUL appel sur les passages clés (au lieu d'un appel par morceau + une synthèse).
        # C'est 3 à 4 fois plus rapide ; l'analyse complète garde la lecture morceau par morceau.
        budget = 5500  # moins de texte à lire = moins d'attente sur un PC
        per = max(budget // len(chunks), 1500)
        print(f"Mode rapide sur ordinateur : lecture de {len(chunks)} passages clés en une seule fois...", file=sys.stderr)
        words = {"resume": 300, "revue": 420, "litterature": 350}.get(kind, 300)
        return call_qwen(final_prompt.format(text="\n\n[...]\n\n".join(c[:per] for c in chunks))
                         + f"\n\n(Sois concis : {words} mots au maximum.)", max_tokens=int(words * 2.2))

    print(f"Thèse longue : {len(chunks)} morceaux à analyser (patience)...", file=sys.stderr)
    partials = []
    for i, chunk in enumerate(chunks, 1):
        _check_cancel()
        print(f"  morceau {i}/{len(chunks)}", file=sys.stderr)
        partials.append(call_qwen(partial_prompt.format(text=chunk), max_tokens=450))

    combined = "\n\n".join(partials)
    if len(combined) > max_chars and _depth < 4 and len(combined) < len(text):
        # les notes sont encore trop longues : on les condense un niveau de plus
        return summarize_text(combined, partial_prompt, final_prompt, _depth + 1, kind)
    return call_qwen(final_prompt.format(text=combined[: max_chars * 2]))


def load_thesis_text(pdf_path: str | None = None, thesis_id: str | None = None) -> str:
    """Texte de la thèse, quelle que soit la source (PDF de l'utilisateur ou base EMINES)."""
    if pdf_path:
        return extract_text_from_pdf(pdf_path)
    if thesis_id:
        return fetch_thesis_from_database(thesis_id)
    raise ValueError("Fournir un PDF ou un identifiant de thèse.")


def summarize_thesis(pdf_path: str | None = None, thesis_id: str | None = None) -> str:
    """Fonctionnalité 1 : résumé structuré de la thèse."""
    _fast_info.clear()
    return summarize_text(load_thesis_text(pdf_path, thesis_id), kind="resume") + _fast_note()


def check_numbers(answer: str, source: str) -> str:
    """Vérifie que les chiffres cités dans la revue figurent bien dans la thèse (contrôle fait par le programme)."""
    src = re.sub(r"[\s\u00a0\u202f]", "", source).replace(",", ".")
    bad = []
    for m in re.finditer(r"(?<![\w/.])\d[\d\s\u00a0.,]*\d(?:\s?%)?|(?<![\w/.])\d(?:\s?%)", answer):
        tok = re.sub(r"[\s\u00a0\u202f%]", "", m.group(0)).replace(",", ".").strip(".")
        if not tok or len(tok) < 2 or re.fullmatch(r"(19|20)\d\d", tok) or tok in ("10", "100"):
            continue  # années et nombres triviaux : non contrôlés
        if tok not in src and tok not in bad:
            bad.append(tok)
    if not bad:
        return ""
    return ("\n\n---\nContrôle des chiffres : " + ", ".join(bad[:8]) + " ne se retrouve pas tel quel dans le texte lu "
            "(il peut venir d'un passage non lu ou d'une reformulation) : à vérifier dans la thèse avant de l'utiliser.")


_ID_FIELDS = ["Titre", "Auteurs", "Établissement", "Année", "Type de document"]


def thesis_identity(text: str) -> dict:
    """Identité du document lue sur la page de garde : le modèle recopie, le programme vérifie que tout figure bien dans le texte."""
    head = re.sub(r"[ \t\u00a0]+", " ", text[:4500])
    head = re.sub(r"\n\s*\n+", "\n", head).strip()
    raw = ""
    try:
        raw = call_qwen(IDENTITY_PROMPT.format(text=head), max_tokens=200)
    except Exception as e:
        if "annul" in str(e).lower():
            raise
    pat = re.compile(r"^[\s>*#\-•\d.)]*\**\s*(" + "|".join(map(re.escape, _ID_FIELDS)) + r")\s*\**\s*:\s*\**\s*(.*)$", re.I)
    got = {}
    for line in raw.splitlines():
        m = pat.match(line)
        if m:
            key = next(k for k in _ID_FIELDS if k.lower() == m.group(1).lower())
            got[key] = m.group(2).strip(" *\"«»")
    norm = lambda t: re.sub(r"[^a-z0-9 ]", " ", re.sub(r"[àâä]", "a", re.sub(r"[éèêë]", "e", re.sub(r"[îï]", "i", re.sub(r"[ôö]", "o", re.sub(r"[ùûü]", "u", t.lower()))))))
    nh = " " + norm(head) + " "
    out = {}
    for k in _ID_FIELDS:
        v = got.get(k, "")
        if not v or v.lower().rstrip(".") in ("non précisé", "non precise", "n/a", "-"):
            out[k] = ""
            continue
        if k == "Type de document":
            out[k] = v
            continue
        words = [w for w in norm(v).split() if len(w) >= 3]
        found = sum(1 for w in words if " " + w + " " in nh or w in nh)
        out[k] = v if words and found / len(words) >= 0.7 else ""   # absent du texte : on n'invente pas
    if not out["Année"]:
        years = re.findall(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)", head)
        if years:
            out["Année"] = max(set(years), key=lambda y: (years.count(y), y))
    if not out["Type de document"]:
        m = re.search(r"th[èe]se de doctorat|th[èe]se|m[ée]moire de (?:master|fin d.[ée]tudes)|projet de fin d.[ée]tudes|article", head, re.I)
        if m:
            out["Type de document"] = m.group(0).capitalize()
    if not out["Établissement"]:
        m = re.search(r"(?:universit[ée]|[ée]cole|facult[ée]|institut)[^\n]{3,80}", head, re.I)
        if m:
            out["Établissement"] = m.group(0).strip(" ,.-")
    return {k: (v or "Non précisé") for k, v in out.items()}


def identity_block(ident: dict) -> str:
    return "\n".join(f"- {k} : {ident.get(k, 'Non précisé')}" for k in _ID_FIELDS)


_ID_LINE = re.compile(r"^[\s>*#\-•]*\**\s*(?:titre|auteurs?|établissement|etablissement|année|annee|type de document)\s*\**\s*:", re.I)


def apply_identity(review: str, ident: dict) -> str:
    """Une seule fiche d'identité, en tête : on retire toute fiche ou ligne d'identité écrite par le modèle, puis on ajoute la bonne."""
    out, skipping = [], False
    for line in review.splitlines():
        if re.search(r"fiche d.identit", line, re.I):
            skipping = True            # titre de la rubrique écrite par le modèle : on saute tout son contenu
            continue
        if skipping and line.strip() and not _ID_LINE.match(line):
            skipping = False           # première ligne qui n'est plus une ligne d'identité : la rubrique suivante commence
        if (skipping and not line.strip()) or _ID_LINE.match(line):
            continue
        out.append(line)
    body = re.sub(r"^\s*\n+", "", "\n".join(out)).rstrip()
    body = re.sub(r"\n{3,}", "\n\n", body)
    return "1. Fiche d'identité\n" + identity_block(ident) + "\n\n" + body


def review_thesis(pdf_path: str | None = None, thesis_id: str | None = None) -> str:
    """Fonctionnalité 2 : revue scientifique qualitative (fiches d'extraction par passage, puis synthèse), sans aucune note."""
    _fast_info.clear()
    text = load_thesis_text(pdf_path, thesis_id)
    ident = thesis_identity(text)
    idb = identity_block(ident)
    chunks = select_chunks(text, "revue")
    if len(chunks) == 1:
        review = call_qwen(REVIEW_FINAL_PROMPT.format(text=chunks[0][:7000]), max_tokens=950)
    else:
        print(f"Revue scientifique : lecture de {len(chunks)} passages clés, un par un...", file=sys.stderr)
        fiches = []
        for i, chunk in enumerate(chunks, 1):
            _check_cancel()
            print(f"  passage {i}/{len(chunks)}", file=sys.stderr)
            fiches.append(f"[Passage {i}]\n" + call_qwen(REVIEW_NOTES_PROMPT.format(text=chunk[:4500]), max_tokens=260))
        review = call_qwen(REVIEW_FINAL_PROMPT.format(text="\n\n".join(fiches)), max_tokens=950)
    review = apply_identity(strip_grades(review), ident)
    return review + check_numbers(review, text) + _fast_note()


def literature_review_thesis(pdf_path: str | None = None, thesis_id: str | None = None) -> str:
    """Fonctionnalité 3 : revue de littérature construite à partir des travaux cités dans la thèse."""
    _fast_info.clear()
    return summarize_text(load_thesis_text(pdf_path, thesis_id), LIT_NOTES_PROMPT, LIT_FINAL_PROMPT,
                          kind="litterature") + _fast_note()


_LIMIT_WORDS = re.compile(r"limit(?:e|es|ation|ations|é|ée|és)\b|limitations?\b|limits? of|perspectives?\b|travaux futurs|recherches futures|future work|"
                          r"pistes? (?:de|d.)\s*(?:recherche|am[ée]lioration)|difficult[ée]s?\b|n.a pas pu|ne permet pas|hypoth[èe]ses? simplificatrices?|"
                          r"restreint|manque de donn[ée]es|cas d.[ée]tude unique", re.I)


def thesis_subject(text: str, ident: dict) -> str:
    """Sujet précis : une phrase tirée de la page de garde, du résumé et de l'introduction (et non d'un passage au hasard)."""
    head = re.sub(r"\n\s*\n+", "\n", text[:6500]).strip()
    try:
        out = call_qwen(SUJET_PROMPT.format(text=head), max_tokens=110)
    except Exception as e:
        if "annul" in str(e).lower() or "arrêtée" in str(e).lower():
            raise
        out = ""
    out = re.sub(r"\s+", " ", out).strip(" *\"«»-•")
    out = re.sub(r"^(?:sujet|phrase)\s*:\s*", "", out, flags=re.I)
    if len(out.split()) < 5:                  # repli : le titre lu sur la page de garde
        t = ident.get("Titre", "")
        return t if t and t != "Non précisé" else ""
    return out


def thesis_limits(text: str) -> str:
    """Limites reconnues par l'auteur : on cherche les passages qui en parlent (conclusion, perspectives), puis on les résume."""
    body = strip_references(text)
    spots, last = [], -10_000
    for m in _LIMIT_WORDS.finditer(body):
        if m.start() - last > 900:
            spots.append(m.start()); last = m.start()
    if not spots:
        return "Non mentionnées explicitement par l'auteur"
    spots = sorted(spots, key=lambda p: -p)[:4][::-1]    # de préférence près de la fin (conclusion, perspectives)
    passages = "\n---\n".join(body[max(0, p - 350): p + 750].strip() for p in spots)
    try:
        out = call_qwen(LIMITES_PROMPT.format(text=passages[:4200]), max_tokens=130)
    except Exception as e:
        if "annul" in str(e).lower() or "arrêtée" in str(e).lower():
            raise
        return "Non mentionnées explicitement par l'auteur"
    out = re.sub(r"\s+", " ", out).strip(" *\"«»-•")
    out = re.sub(r"^(?:limites?)\s*:\s*", "", out, flags=re.I)
    return out if len(out.split()) >= 3 else "Non mentionnées explicitement par l'auteur"


def parse_fiche(text: str) -> dict:
    """Découpe une fiche « Intitulé : valeur » en champs (tolère le gras, les puces et les numéros)."""
    names = [k for k, _ in FICHE_FIELDS]
    pat = re.compile(r"^[\s>*#\-•\d.)]*\**\s*(" + "|".join(map(re.escape, names)) + r")\s*\**\s*:\s*\**\s*(.*)$", re.I)
    out, cur = {}, None
    for line in text.splitlines():
        m = pat.match(line)
        if m:
            cur = next(k for k in names if k.lower() == m.group(1).lower())
            out[cur] = m.group(2).strip()
        elif cur and line.strip():
            out[cur] += " " + line.strip()
    return out


def _cell(value: str, limit: int = 260) -> str:
    value = re.sub(r"\s+", " ", (value or "").replace("|", "/")).strip(" *")
    if not value or value.lower().rstrip(".") in ("non précisé", "non precise", "n/a", "-"):
        return "Non précisé"
    return value if len(value) <= limit else value[:limit].rsplit(" ", 1)[0] + "…"


def _short_name(name: str, limit: int = 34) -> str:
    name = re.sub(r"[_\-]+", " ", name).strip()
    return name if len(name) <= limit else name[:limit].rsplit(" ", 1)[0] + "…"


def comparison_table(names: list[str], fiches: list[dict], idents: list[dict] | None = None) -> str:
    """Tableau Markdown : une ligne par critère, une colonne par thèse (construit par le programme, donc toujours bien rangé)."""
    head = "| Critère | " + " | ".join(f"**Thèse {i}** — {_short_name(n)}" for i, n in enumerate(names, 1)) + " |"
    sep = "|---|" + "---|" * len(names)
    rows = [head, sep]
    if idents:
        for key, label in (("Titre", "Titre"), ("Auteurs", "Auteur(s)"), ("Établissement", "Établissement"), ("Année", "Année")):
            rows.append(f"| **{label}** | " + " | ".join(_cell(i.get(key, "")) for i in idents) + " |")
    for key, label in FICHE_FIELDS:
        rows.append(f"| **{label}** | " + " | ".join(_cell(f.get(key, "")) for f in fiches) + " |")
    return "\n".join(rows)


def common_keywords(fiches: list[dict]) -> list[str]:
    sets = []
    for f in fiches:
        words = {_plain(w).strip(" .;:*") for w in re.split(r"[,;]", f.get("Mots-clés", "")) if len(w.strip()) > 2}
        sets.append(words - {"non precise"})
    if not sets or any(not s for s in sets):
        return []
    return sorted(set.intersection(*sets))


def compare_theses(pdf_paths: list[str]) -> str:
    """Fonctionnalité 4 : compare plusieurs thèses (tableau comparatif bien rangé + analyse courte)."""
    if len(pdf_paths) < 2:
        raise ValueError("Il faut choisir au moins 2 thèses pour les comparer.")
    if len(pdf_paths) > MAX_THESES:
        raise ValueError(f"Maximum {MAX_THESES} thèses à la fois.")
    names, raws, fiches, idents = [], [], [], []
    for i, path in enumerate(pdf_paths, 1):
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"Lecture de la thèse {i}/{len(pdf_paths)} : {name}", file=sys.stderr)
        full = extract_text_from_pdf(path)
        idents.append(thesis_identity(full))
        raw = summarize_text(full, PARTIAL_PROMPT, FICHE_PROMPT)
        _fast_info.clear()
        fiche = parse_fiche(raw)
        if len(fiche) < 3:  # le modèle n'a pas respecté le format : on garde son texte tel quel dans la case « Problématique »
            fiche = {"Problématique": re.sub(r"\s+", " ", raw).strip()}
        print("  sujet et limites de cette thèse...", file=sys.stderr)
        _check_cancel()
        sujet = thesis_subject(full, idents[-1])
        if sujet:
            fiche["Sujet"] = sujet
        _check_cancel()
        fiche["Limites"] = thesis_limits(full)
        names.append(name)
        raws.append(raw)
        fiches.append(fiche)
    table = comparison_table(names, fiches, idents)
    common = common_keywords(fiches)
    kw = (", ".join(common) if common else "aucun mot-clé identique n'apparaît dans toutes les fiches")
    print("Rédaction de l'analyse comparative...", file=sys.stderr)
    fiche_txt = "\n\n".join(f"### Thèse {i} : {_short_name(n)}\n" + "\n".join(f"{k} : {_cell(f.get(k, ''), 400)}" for k, _ in FICHE_FIELDS)
                             for i, (n, f) in enumerate(zip(names, fiches), 1))
    analysis = strip_grades(call_qwen(COMPARE_PROMPT.format(n=len(names), fiches=fiche_txt), max_tokens=520))
    return (f"# Comparaison de {len(names)} thèses\n\n## Tableau comparatif\n\n{table}\n\n"
            f"**Mots-clés communs :** {kw}\n\n## Analyse comparative\n\n{analysis}")


TASKS = {
    "resume": {"function": summarize_thesis, "title": "RÉSUMÉ", "suffix": "_resume.txt"},
    "revue": {"function": review_thesis, "title": "REVUE SCIENTIFIQUE", "suffix": "_revue.txt"},
    "litterature": {"function": literature_review_thesis, "title": "REVUE DE LITTÉRATURE",
                    "suffix": "_revue_litterature.txt"},
    "comparaison": {"function": None, "title": "COMPARAISON DE THÈSES", "suffix": "_comparaison.txt"},
}


def choose_task() -> str | None:
    """Fenêtre avec deux boutons : résumé ou revue scientifique (repli : question au terminal)."""
    try:
        import tkinter as tk

        choice = {"value": None}
        root = tk.Tk()
        root.title("Agent de veille scientifique EMINES")
        root.attributes("-topmost", True)

        def pick(value):
            choice["value"] = value
            root.destroy()

        tk.Label(root, text="Que voulez-vous faire ?", font=("Arial", 13), padx=30, pady=15).pack()
        tk.Button(root, text="1 - Résumer une thèse", width=44, pady=8,
                  command=lambda: pick("resume")).pack(padx=30, pady=5)
        tk.Button(root, text="2 - Rédiger la revue scientifique d'une thèse", width=44, pady=8,
                  command=lambda: pick("revue")).pack(padx=30, pady=5)
        tk.Button(root, text="3 - Rédiger la revue de littérature (travaux cités)", width=44, pady=8,
                  command=lambda: pick("litterature")).pack(padx=30, pady=5)
        tk.Button(root, text="4 - Comparer plusieurs thèses", width=44, pady=8,
                  command=lambda: pick("comparaison")).pack(padx=30, pady=(5, 20))
        root.mainloop()
        return choice["value"]
    except Exception:
        answer = input("Que faire ?  1 = résumé, 2 = revue scientifique, 3 = revue de littérature, "
                       "4 = comparaison : ").strip()
        return {"1": "resume", "2": "revue", "3": "litterature", "4": "comparaison"}.get(answer)

# --------------------------------------------------------------------------
# 5. Interface web « U-Research » : s'ouvre dans le navigateur, sur cet ordinateur uniquement
# --------------------------------------------------------------------------
import hashlib
import hmac
import json
import secrets
import shutil
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import quote, unquote, urlparse

ACCOUNTS_FILE = os.path.join(DATA_DIR, "comptes.json")
RESULTS_DIR = os.path.join(DATA_DIR, "Resultats")
EMAIL_RE = re.compile(r"[^@\s]+@([A-Za-z0-9-]+\.)*um6p\.ma", re.I)
MAX_UPLOAD = 100 * 1024 * 1024  # 100 Mo par PDF

HISTORY_FILE = os.path.join(DATA_DIR, "historique.json")

SESSIONS: dict[str, str] = {}  # jeton de session -> e-mail
_fails: dict[str, list] = {}  # e-mail -> [nombre d'échecs, heure du premier échec]
UPLOADS: dict[str, str] = {}  # identifiant -> chemin du document reçu (conservé dans la bibliothèque)
UPLOAD_DIR = ""  # (ancien réglage, plus utilisé)
LIB_DIR = os.path.join(DATA_DIR, "Bibliotheque")  # documents ajoutés par l'utilisateur
DATA_EXT = (".csv", ".tsv", ".xlsx", ".xls")  # fichiers de données acceptés (analyse de données)


def _fid(path: str) -> str:
    return hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:16]


def _register(path: str) -> str:
    fid = _fid(path)
    UPLOADS[fid] = path
    return fid


def _save_to_library(name: str, raw: bytes) -> str:
    """Enregistre le fichier dans la bibliothèque (sans doublon si le contenu est identique)."""
    os.makedirs(LIB_DIR, exist_ok=True)
    base, ext = os.path.splitext(name)
    path, n = os.path.join(LIB_DIR, name), 1
    digest = hashlib.sha256(raw).digest()
    while os.path.exists(path):
        with open(path, "rb") as f:
            if hashlib.sha256(f.read()).digest() == digest:
                return path
        n += 1
        path = os.path.join(LIB_DIR, f"{base} ({n}){ext}")
    with open(path, "wb") as f:
        f.write(raw)
    return path


def _file_info(path: str) -> dict:
    st = os.stat(path)
    return {"id": _register(path), "name": os.path.basename(path), "size": st.st_size, "date": st.st_mtime,
            "kind": "data" if path.lower().endswith(DATA_EXT) else "pdf"}
JOB_LOCK = threading.Lock()
JOB = {"state": "idle", "log": [], "result": "", "title": "", "filename": "", "saved": "", "error": ""}


# ---- comptes locaux (mot de passe jamais stocké en clair) -------------------
def _load_accounts() -> dict:
    try:
        with open(ACCOUNTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_accounts(accounts: dict):
    with open(ACCOUNTS_FILE, "w", encoding="utf-8") as f:
        json.dump(accounts, f, indent=1)


def _hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return salt.hex(), digest.hex()


def _password_ok(password: str, salt_hex: str, hash_hex: str) -> bool:
    _, digest = _hash_password(password, bytes.fromhex(salt_hex))
    return hmac.compare_digest(digest, hash_hex)


def _display_name(email: str) -> str:
    """dalila.chahli@emines.um6p.ma -> « Dalila Chahli »"""
    parts = [p for p in re.split(r"[._\-]+", email.split("@")[0]) if p and not p.isdigit()]
    return " ".join(p.capitalize() for p in parts[:3]) or email


def _current_key() -> str:
    """Toujours Llama 3.2 3B sur le PC : aucune clé à fournir."""
    return LOCAL_KEY


# ---- exécution d'une tâche en arrière-plan ----------------------------------
class _LogStream:
    """Récupère les messages de progression (« morceau 3/11 », pauses...) pour les afficher."""

    def write(self, text):
        for line in str(text).splitlines():
            if line.strip():
                with JOB_LOCK:
                    JOB["log"].append(line.strip())
        try:
            sys.__stderr__.write(text)
        except Exception:
            pass
        return len(text)

    def flush(self):
        pass


def _run_job(task_name: str, paths: list[str], full: bool = False):
    global FULL_MODE
    FULL_MODE = bool(full)
    CANCEL.use("job")   # l'arrêt de l'analyse ne touche que cette analyse (pas les discussions)
    old_stderr = sys.stderr
    sys.stderr = _LogStream()
    try:
        task = TASKS[task_name]
        if task_name == "comparaison":
            result = compare_theses(paths)
            names = "_".join(os.path.splitext(os.path.basename(p))[0][:20] for p in paths[:3])
            filename = "comparaison_" + names + ".txt"
        elif len(paths) == 1:
            result = task["function"](pdf_path=paths[0])
            filename = os.path.splitext(os.path.basename(paths[0]))[0] + task["suffix"]
        else:  # plusieurs documents : on les traite l'un après l'autre
            parts = []
            for k, p in enumerate(paths, 1):
                _check_cancel()
                print(f"Document {k}/{len(paths)} : {os.path.basename(p)}", file=sys.stderr)
                parts.append("===== " + os.path.basename(p) + " =====\n\n" + task["function"](pdf_path=p))
            result = "\n\n\n".join(parts)
            filename = "plusieurs_documents" + task["suffix"]
        os.makedirs(RESULTS_DIR, exist_ok=True)
        saved = os.path.join(RESULTS_DIR, filename)
        with open(saved, "w", encoding="utf-8") as f:
            f.write(result)
        with JOB_LOCK:
            JOB.update(state="done", result=result, title=task["title"], filename=filename, saved=saved, error="")
    except (Exception, SystemExit) as e:
        with JOB_LOCK:
            JOB.update(state="error", error=str(e) or e.__class__.__name__, result="")
    finally:
        CANCEL.clear()
        sys.stderr = old_stderr

# ---- chatbot : questions-réponses, avec ou sans thèse jointe ----------------
CHAT_SYSTEM = (
    "Tu es U-Research, l'assistant de veille scientifique de l'EMINES (UM6P), spécialisé en supply chain "
    "management et en recherche scientifique. Tu réponds en français (même si les documents sont en anglais), de façon claire et concise, "
    "en t'adaptant au niveau de la personne ; tu ne changes de langue que si la personne écrit sa question dans une autre langue. RÈGLE ABSOLUE : n'invente JAMAIS "
    "d'information sur une personne, une thèse, un article, une publication, un chiffre ou une source. Si une information ne vient ni des documents joints "
    "ni des résultats de recherche fournis plus bas, et que tu n'en es pas sûr à 100 %, réponds « Je n'ai pas cette information de façon fiable » "
    "et propose d'utiliser l'onglet « Articles scientifiques » (recherche automatique sur OpenAlex, HAL…). Ne dis pas que tu ne peux pas "
    "consulter de sources : le programme sait chercher dans des bases scientifiques."
)
CHAT_THESIS_RULE = (
    "\n\nL'utilisateur a joint à la conversation le ou les document(s) PDF suivant(s) : {names}. "
    "Ils ont bien été lus par le programme : ne dis JAMAIS que tu ne vois pas de PDF. Voici les extraits les plus "
    "pertinents pour la dernière question (chacun commence par le nom du document). Appuie-toi d'abord sur eux, "
    "indique quand la réponse vient du document, et dis-le si les extraits ne contiennent pas la réponse. "
    "Pour un résumé complet ou une revue complète, l'utilisateur peut cliquer sur « Résumer » ou « Revue "
    "scientifique » sous la barre de saisie.\n\n=== EXTRAITS ===\n"
)
MODE_PROMPTS = {
    "idees": CHAT_SYSTEM + (
        " Mode « Explorer une idée de recherche » : aide la personne à transformer une idée en projet de recherche. "
        "Reformule la problématique, propose 2 à 3 angles d'étude originaux, des questions de recherche, des méthodes "
        "adaptées, des mots-clés pour la recherche bibliographique et les risques à anticiper. Si l'idée est vague, "
        "pose d'abord 2 questions précises."),
    "donnees": CHAT_SYSTEM + (
        " Mode « Analyser des données » : tu aides à comprendre et analyser des jeux de données. Appuie-toi uniquement "
        "sur le résumé statistique fourni (n'invente jamais de chiffres), signale les valeurs manquantes ou aberrantes "
        "et propose des analyses ou des tests adaptés, avec des explications simples."),
    "conseils": CHAT_SYSTEM + (
        " Mode « Conseils académiques » : tu conseilles un étudiant ou un chercheur sur la méthodologie, le plan d'un "
        "mémoire ou d'une thèse, la rédaction scientifique, la bibliographie, la citation, le choix d'une revue et la "
        "gestion du temps. Donne des conseils concrets, par étapes, et signale ce qui dépend des règles de son école."),
}
DATA_CACHE: dict[str, str] = {}  # identifiant du fichier de données -> résumé statistique
DATA_RULE = ("\n\nL'utilisateur a joint le ou les fichier(s) de données suivant(s) : {names}. Ils ont bien été lus. "
             "Voici leur résumé statistique calculé par le programme (n'invente aucun autre chiffre) :\n\n"
             "=== DONNÉES ===\n")


def summarize_data_file(path: str, max_chars: int = 5500) -> str:
    """Résumé statistique d'un fichier CSV / Excel (colonnes, valeurs manquantes, statistiques, corrélations)."""
    pd = ensure_package("pandas")
    low = path.lower()
    if low.endswith((".xlsx", ".xls")):
        ensure_package("openpyxl")
        sheets = pd.read_excel(path, sheet_name=None, nrows=200000)
        sheet_name, df = next(iter(sheets.items()))
        head = f"Classeur Excel, feuille « {sheet_name} »" + (f" (autres feuilles : {', '.join(list(sheets)[1:6])})" if len(sheets) > 1 else "")
    else:
        df = pd.read_csv(path, sep=None, engine="python", nrows=200000, encoding_errors="replace")
        head = "Fichier CSV"
    if df.empty or len(df.columns) == 0:
        raise ValueError("Ce fichier ne contient aucune donnée lisible.")
    out = [f"{head} : {os.path.basename(path)}", f"{len(df)} lignes x {len(df.columns)} colonnes."]
    miss = df.isna().mean() * 100
    out.append("Colonnes (type, % de valeurs manquantes) : " + "; ".join(
        f"{str(c)[:40]} ({df[c].dtype}, {miss[c]:.0f} %)" for c in list(df.columns)[:40]))
    num = df.select_dtypes("number")
    if not num.empty:
        d = num.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3).head(12)
        out.append("Statistiques des colonnes numériques (effectif, moyenne, écart-type, min, médiane, max) :\n"
                   + d.to_string(max_colwidth=30))
        if num.shape[1] >= 2:
            c = num.corr().abs().unstack()
            pairs = sorted({tuple(sorted(k)): v for k, v in c.items() if k[0] != k[1] and v >= 0.5}.items(), key=lambda kv: -kv[1])[:6]
            if pairs:
                out.append("Corrélations fortes (|r| >= 0,5) : " + "; ".join(
                    f"{a} / {b} : {num[a].corr(num[b]):.2f}" for (a, b), _ in pairs))
    cat = df.select_dtypes(exclude="number")
    for col in list(cat.columns)[:6]:
        top = cat[col].astype(str).value_counts().head(5)
        out.append(f"Valeurs les plus fréquentes de « {str(col)[:40]} » : " + "; ".join(f"{str(k)[:30]} ({v})" for k, v in top.items()))
    out.append("Cinq premières lignes :\n" + df.head(5).to_string(max_colwidth=25))
    return "\n\n".join(out)[:max_chars]


CHAT_CHUNKS: dict[str, list[str]] = {}  # identifiant du PDF -> morceaux de texte
_STOP = set("le la les un une des du de d l et ou à a au aux en dans sur par pour avec sans que qui quoi est sont "
            "ce cette ces se son sa ses leur leurs il elle ils elles on nous vous je tu me te ne pas plus the of "
            "and to in is are for on with this that what how quel quelle quels quelles comment pourquoi".split())


def _words(text: str) -> list[str]:
    import unicodedata
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return [w for w in re.findall(r"[a-z0-9]{3,}", text) if w not in _STOP]


def best_excerpts(chunks: list[str], question: str, budget: int = 6000) -> str:
    """Choisit les passages de la thèse les plus proches de la question (sans appel supplémentaire à l'API)."""
    q = set(_words(question))
    if not q:
        return "\n\n".join(chunks[:3])[:budget]
    n = len(chunks)
    docs = [set(_words(c)) for c in chunks]
    scored = []
    for i, d in enumerate(docs):
        score = 0.0
        for w in q & d:
            df = sum(1 for x in docs if w in x)
            score += 1.0 + (n / df) ** 0.5  # un mot rare dans la thèse compte davantage
        scored.append((score, i))
    picked, used = [], 0
    for score, i in sorted(scored, reverse=True):
        if score <= 0 and picked:
            break
        if used + len(chunks[i]) > budget and picked:
            continue
        picked.append(i)
        used += len(chunks[i])
    return "\n\n---\n\n".join(chunks[i] for i in sorted(picked))


def chat_answer(history: list[dict], chunks: list[str] | None, names: list[str] | None = None,
                mode: str | None = None, data_text: str = "", web_text: str = "") -> str:
    system = MODE_PROMPTS.get(mode or "", CHAT_SYSTEM)
    if web_text:
        system += ("\n\nRÉSULTATS DE RECHERCHE EN LIGNE (articles trouvés automatiquement ; seuls titre et résumé sont connus). Appuie-toi sur eux et cite le numéro [n] "
                   "de chaque information qui en vient ; si aucun ne répond à la question, dis-le clairement.\n" + web_text)
    if data_text:
        system += DATA_RULE.format(names=", ".join(names or ["données"])) + data_text
    if chunks:
        last_q = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
        system += CHAT_THESIS_RULE.format(names=", ".join(names or ["document.pdf"])) + best_excerpts(
            chunks, last_q, 3500 if get_engine() == "local" else 6000)
    system += "\n\nRappel : réponds en français (sauf si la dernière question est écrite dans une autre langue)."
    return call_qwen(messages=history, system=system, max_tokens=900)

TITLE_PROMPT = """Voici une discussion entre un utilisateur et un assistant de recherche scientifique.
Écris le TITRE de cette discussion : une courte phrase en français de 3 à 7 mots qui résume le sujet de TOUTE la
discussion. Ce n'est ni une question, ni un ordre : c'est un titre qui décrit le sujet.
Exemples : « Revue scientifique d'une thèse sur la logistique » ; « Comparaison de deux thèses en optimisation » ;
« h-index d'un chercheur de l'EMINES » ; « Articles récents sur la flottation du phosphate ».
Réponds uniquement par le titre, sans guillemets ni point final.

DISCUSSION :
{text}"""
_Q_START = re.compile(r"^(quel|quelle|quels|quelles|comment|pourquoi|qu'|que |quoi|est-ce|peux|peut|pouvez|pourrais|donne|donnez|"
                      r"explique|expliquez|r[ée]sume|r[ée]sumez|dis|dites|montre|montrez|aide|aidez|cherche|trouve|"
                      r"what|how|why|can you|please)\b", re.I)


def _clean_title(t: str) -> str:
    t = (t or "").strip().splitlines()[0] if (t or "").strip() else ""
    t = re.sub(r"^(?:titre|title)\s*[:\-–]\s*", "", t.strip(), flags=re.I)
    t = t.strip(" \"'«»“”*#_`.:;!?-–—\t")
    t = re.sub(r"\s+", " ", t)
    if len(t) > 60:
        t = t[:60].rsplit(" ", 1)[0].rstrip(" ,;:-–") + "…"
    return t[:1].upper() + t[1:] if t else ""


_TITLE_STOP = set("""le la les un une des de du d l et ou a au aux en dans sur pour par avec sans ce cet cette ces mon ma mes ton ta tes son sa ses notre nos
votre vos leur leurs je tu il elle on nous vous ils elles me moi toi lui qui que quoi dont ou est sont etre ete fait fais faire faites donne donner donnez
peux peut pouvez veux voudrais voulez stp svp merci bonjour salut quel quelle quels quelles comment pourquoi combien quand pas plus tres tout tous toute
toutes ainsi alors aussi comme mais donc car si ne y ca cela ceci document documents pdf fichier fichiers fichier aide aidez moi-meme texte voici voila
the of and for with from this that what how please explique expliquer expliquez cherche cherches chercher trouve trouver montre montrer parle parler dis dire deux trois quatre h-index index""".split())
_TITLE_KINDS = [
    (r"compar", "Comparaison de thèses"),
    (r"revue de litt|[ée]tat de l.art", "Revue de littérature"),
    (r"revue scientifique|\brevue\b", "Revue scientifique"),
    (r"r[ée]sum", "Résumé"),
    (r"h[\s-]?index|facteur d.impact|impact factor|quartile|sjr", "Indicateurs bibliométriques"),
    (r"piste|existe[- ]t[- ]il", "Piste dans les thèses EMINES"),
    (r"article|publication|litt[ée]rature", "Articles scientifiques"),
]


def _fallback_title(messages: list) -> str:
    """Titre sans IA : type de demande + mots du sujet (jamais la question recopiée)."""
    first = next((m for m in messages if m.get("role") == "user"), {})
    text = str(first.get("content", ""))
    low = text.lower()
    kind = next((lab for pat, lab in _TITLE_KINDS if re.search(pat, low)), "")
    words, seen = [], set()
    for w in re.findall(r"[\wÀ-ÿ'’-]+", low):
        w = w.strip("'’-")
        k = _fold(w)
        if len(w) < 4 or k in _TITLE_STOP or k in seen or k in ("these", "theses", "revue", "resume", "articles", "article", "comparer", "compare", "memoire"):
            continue
        seen.add(k)
        words.append(w)
    topic = " ".join(words[:3])
    if kind and topic:
        return f"{kind} : {topic}"[:60]
    if kind:
        files = [str(f) for f in (first.get("files") or [])]
        return (f"{kind} : {os.path.splitext(files[0])[0][:35]}" if files else kind)[:60]
    return (topic[:1].upper() + topic[1:]) if topic else "Nouvelle discussion"


def make_title(messages: list) -> str:
    """Titre court résumant toute la discussion (rédigé par l'IA ; repli par mots-clés)."""
    lines, total = [], 0
    for m in messages[-8:]:
        who = "Utilisateur" if m.get("role") == "user" else "Assistant"
        extra = (" (documents joints : " + ", ".join(str(f)[:40] for f in m.get("files", [])[:3]) + ")") if m.get("files") else ""
        txt = re.sub(r"\s+", " ", str(m.get("content", ""))).strip()[:320 if who == "Utilisateur" else 220]
        line = f"{who}{extra} : {txt}"
        total += len(line)
        if total > 1500:
            break
        lines.append(line)
    title = ""
    try:
        title = _clean_title(call_qwen(TITLE_PROMPT.format(text="\n".join(lines)), max_tokens=28))
    except (Exception, SystemExit):
        title = ""
    if not title or len(title.split()) < 2 or _Q_START.match(title) or title.lower() in ("nouvelle discussion", "titre"):
        title = _fallback_title(messages)
    return title


HISTORY_LOCK = threading.Lock()
LOCAL = {"state": "idle", "message": "", "pct": 0}  # préparation de Llama 3.2 3B local (démarrage, téléchargement)
LOCAL_LOCK = threading.Lock()


def _prepare_local():
    def report(msg, pct=None):
        with LOCAL_LOCK:
            LOCAL["message"] = msg
            if pct is not None:
                LOCAL["pct"] = pct
    try:
        ensure_local_model(report)
        with LOCAL_LOCK:
            LOCAL.update(state="ready", message=local_label() + " est prêt : l'agent fonctionne maintenant sur cet ordinateur.", pct=100)
    except (Exception, SystemExit) as e:
        with LOCAL_LOCK:
            LOCAL.update(state="error", message=str(e) or e.__class__.__name__)


def _load_history() -> dict:
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_history(hist: dict):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(hist, f, ensure_ascii=False)


# ---- serveur ----------------------------------------------------------------

# --------------------------------------------------------------------------
# h-index d'un chercheur : le nom est vérifié mot par mot, seul le h-index de la personne qui correspond exactement est donné.
# Jamais de chiffre inventé par l'IA : tout vient d'OpenAlex et de Semantic Scholar.
# --------------------------------------------------------------------------
import difflib

_IND_RE = re.compile(r"h[\s_-]?index|indice[\s-]+h\b|bibliom[eé]tri", re.I)
_TITLE_RE = re.compile(r"^(?:(?:pr|prof|professeure?|dr|docteure?|monsieur|madame|mr|mme)\.?\s+)+", re.I)


def indicator_query(text: str):
    """Reconnaît « h-index de X ». Renvoie (type, nom) ou None."""
    if re.search(r"facteur[s]? d['’ ]?impact|impact[\s-]?factor", text or "", re.I) and not _IND_RE.search(text or ""):
        return ("noif", "")
    if not _IND_RE.search(text or ""):
        return None
    kind = "author"
    rest = _IND_RE.sub(" ", re.sub(r"\s+", " ", text)).strip().rstrip(" ?!.;")
    m = re.search(r"(?:(?<![\w'’])(?:de|du|des|d['’]|of|pour|for|on|sur)\s*|:\s*)(?:la |le |l['’]|les |l )?(?:(?:revues?|journal|magazine|auteure?|chercheu[rs]e?)\s+)?(.+)$", rest, re.I)
    name = m.group(1) if m else ""
    if not name:  # pas de préposition : on garde les derniers mots écrits avec une majuscule
        caps = re.findall(r"(?:[A-ZÀ-Ý][\w'’\-]+(?:\s+(?:of|and|&|de|du|la|des)\s+|\s+))*[A-ZÀ-Ý][\w'’\-]+", rest)
        name = caps[-1] if caps else ""
    name = _TITLE_RE.sub("", name.strip(" \"'«»“”?!.,;"))
    name = re.sub(r"^(?:la |le |l['’]|les )", "", name, flags=re.I)
    name = re.sub(r"\s+(?:s['’]il vous pla[iî]t|svp|merci|stp)$", "", name, flags=re.I).strip()
    return (kind, name[:120])


def _num(v, nd=None):
    if v is None or v == "":
        return None
    try:
        return round(float(v), nd) if nd is not None else int(v)
    except (TypeError, ValueError):
        return None


def _tokens(name: str) -> list:
    """Mots du nom, sans accents ni ponctuation ; « Curie, Marie » devient « marie curie »."""
    name = str(name or "")
    if "," in name:
        last, _, first = name.partition(",")
        name = first + " " + last
    return [t for t in re.sub(r"[^a-z0-9 ]", " ", _fold(name).replace("-", " ").replace("'", " ")).split() if t]


def name_match(query: str, cand: str) -> str:
    """« exact » : mêmes mots que le nom écrit (une initiale de deuxième prénom en plus est tolérée, ex. « Marie S. Curie »).
    « proche » : il y a des mots en plus (« Marie Curie Hospital », « Marie Salomea Curie ») ou le prénom n'est qu'une initiale (« M. Curie »).
    « non » sinon. Seul « exact » donne droit à un h-index."""
    q, c = _tokens(query), _tokens(cand)
    if not q or not c:
        return "non"
    if sorted(q) == sorted(c):
        return "exact"
    extra = list(c)
    for t in q:
        if t in extra:
            extra.remove(t)
        else:
            break
    else:   # tous les mots écrits sont dans le nom trouvé
        return "exact" if all(len(t) == 1 for t in extra) else "proche"
    ini = [t for t in c if len(t) == 1]
    rest = [t for t in q if t not in c]
    if rest and q[-1] in c and all(t[0] in ini for t in rest):
        return "proche"
    return "non"


def _from_openalex(name: str, res: dict) -> list:
    """Candidats OpenAlex (nom, établissement, h-index, nombre de travaux)."""
    out = []
    try:
        r = _http_json(f"{OPENALEX_URL}/authors", {"search": name, "per-page": 25,
                       "select": "id,display_name,display_name_alternatives,works_count,summary_stats,last_known_institutions,affiliations"}).json()
        for a in r.get("results", []):
            inst = ", ".join(i.get("display_name", "") for i in (a.get("last_known_institutions") or [])[:2] if i.get("display_name"))
            if not inst:
                inst = ", ".join((x.get("institution") or {}).get("display_name", "") for x in (a.get("affiliations") or [])[:1])
            out.append({"name": a.get("display_name", ""), "alts": a.get("display_name_alternatives") or [], "institution": inst.strip(", "),
                        "works": _num(a.get("works_count")), "h_index": _num((a.get("summary_stats") or {}).get("h_index")),
                        "source": "OpenAlex", "url": str(a.get("id", ""))})
    except Exception as e:
        res["errors"]["OpenAlex"] = str(e)[:150] or e.__class__.__name__
    return out


def _from_s2(name: str, res: dict) -> list:
    out = []
    try:
        headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.getenv("S2_API_KEY") else {}
        r = _http_json(f"{S2_URL}/graph/v1/author/search", {"query": name, "limit": 20,
                       "fields": "name,hIndex,paperCount,affiliations,url"}, headers).json()
        for a in r.get("data", []):
            out.append({"name": a.get("name", ""), "alts": [], "institution": ", ".join((a.get("affiliations") or [])[:2]),
                        "works": _num(a.get("paperCount")), "h_index": _num(a.get("hIndex")), "source": "Semantic Scholar",
                        "url": str(a.get("url") or "")})
    except Exception as e:
        res["errors"]["Semantic Scholar"] = str(e)[:150] or e.__class__.__name__
    return out


def _classify(name: str, cands: list):
    exact, close = [], []
    for c in cands:
        m = name_match(name, c["name"])
        if m != "exact" and any(name_match(name, alt) == "exact" for alt in c["alts"]):   # variante d'écriture connue du même chercheur
            m = "exact"
        if m == "exact":
            exact.append(c)
        elif m == "proche" or difflib.SequenceMatcher(None, " ".join(_tokens(name)), " ".join(_tokens(c["name"]))).ratio() >= 0.8:
            close.append(c)
    return [c for c in exact if c["h_index"] is not None], close


def author_indicators(name: str, hint: str = "") -> dict:
    """UN SEUL h-index : celui du profil dont le nom correspond exactement au nom écrit (le plus complet s'il y a des doublons).
    OpenAlex d'abord ; Semantic Scholar seulement si OpenAlex ne trouve pas ce nom. Les noms proches sont proposés sans h-index."""
    res = {"authors": [], "errors": {}, "notes": [], "close": [], "name": " ".join(str(name).split())}
    if len(_tokens(name)) < 2:
        res["notes"].append("Écrivez le prénom ET le nom : un seul mot ne permet pas d'identifier un chercheur.")
        return res
    cands = _from_openalex(name, res)
    exact, close = _classify(name, cands)
    if not exact:
        c2 = _from_s2(name, res)
        e2, cl2 = _classify(name, c2)
        exact, close = e2, close + cl2
    hint_f = _fold(hint)
    if hint_f:
        keep = [c for c in exact if any(w in _fold(c["institution"]) for w in hint_f.split() if len(w) > 3)]
        if keep:
            exact = keep
    if exact:
        exact.sort(key=lambda c: -(c["works"] or 0))
        res["authors"] = exact[:1]
        if len(exact) > 1:
            res["notes"].append(f"{len(exact)} profils portent exactement ce nom (doublons ou homonymes) : l'agent affiche le plus complet (celui qui a le plus de publications). "
                                "Pour un autre chercheur, écrivez son établissement dans le champ « Établissement ».")
    seen, names = set(), []
    for c in close:
        key = (" ".join(_tokens(c["name"])), _fold(c["institution"]))
        if key not in seen:
            seen.add(key); names.append(c["name"] + (f" ({c['institution']})" if c["institution"] else ""))
    res["close"] = names[:4]
    return res


def _fmt(v, suffix=""):
    return "—" if v is None else (f"{v:,}".replace(",", " ") if isinstance(v, int) else str(v).replace(".", ",")) + suffix


def format_author_indicators(res: dict, name: str) -> str:
    name = res.get("name") or name
    if not res["authors"]:
        msg = f"**h-index de « {name} » : aucun chercheur ne porte exactement ce nom.**"
        if res["errors"]:
            msg += " Source(s) injoignable(s) : " + "; ".join(f"{k} ({v})" for k, v in res["errors"].items()) + "."
        for n in res["notes"]:
            msg += "\n\n" + n
        if res["close"]:
            msg += "\n\nNoms proches trouvés (sans h-index, pour corriger l'orthographe) :\n" + "\n".join(f"- {c}" for c in res["close"]) + "\n\nRelancez avec l'orthographe exacte."
        elif not res["notes"]:
            msg += "\n\nVérifiez l'orthographe (prénom + nom) ou essayez une autre écriture, par exemple avec l'accent ou le nom complet."
        return msg
    a = res["authors"][0]
    out = (f"**h-index de {a['name']} : {_fmt(a['h_index'])}**\n\n"
           f"Établissement : {a['institution'] or 'non indiqué'} · Source : {a['source']}" + (f" — {a['url']}" if a["url"] else "") +
           "\n\nNom vérifié : correspondance exacte avec « " + name + " ».")
    for n in res["notes"]:
        out += "\n\n" + n
    return out


def indicators_reply(kind: str, name: str) -> str:
    """Réponse complète pour le chat (tableau rangé, nom vérifié, sources)."""
    if kind == "noif":
        return "L'agent ne donne plus le facteur d'impact des revues. Il donne le **h-index** d'un chercheur (nom vérifié) : écrivez par exemple « h-index de Marie Curie »."
    if not name:
        return "Pour donner un h-index, j'ai besoin du **nom du chercheur** (prénom + nom). Exemple : « h-index de Marie Curie »."
    return format_author_indicators(author_indicators(name), name)

# ==========================================================================
# RECHERCHE D'ARTICLES SCIENTIFIQUES (OpenAlex, Semantic Scholar, arXiv) + VEILLE
# ==========================================================================
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

OPENALEX_URL = os.getenv("UR_OPENALEX_URL", "https://api.openalex.org")
S2_URL = os.getenv("UR_S2_URL", "https://api.semanticscholar.org")
ARXIV_URL = os.getenv("UR_ARXIV_URL", "http://export.arxiv.org/api/query")
CROSSREF_URL = os.getenv("UR_CROSSREF_URL", "https://api.crossref.org")
PAPER_HEADERS = {"User-Agent": "U-Research/1.0 (EMINES-UM6P; veille scientifique)"}
SOURCE_NAMES = {"openalex": "OpenAlex", "semantic": "Semantic Scholar", "arxiv": "arXiv", "hal": "HAL (thèses et articles)",
                "scopus": "Scopus / ScienceDirect (Elsevier)", "springer": "Springer Nature"}
HAL_URL = os.getenv("UR_HAL_URL", "https://api.archives-ouvertes.fr/search/")
SCOPUS_URL = os.getenv("UR_SCOPUS_URL", "https://api.elsevier.com/content/search/scopus")
SPRINGER_URL = os.getenv("UR_SPRINGER_URL", "https://api.springernature.com/meta/v2/json")
SRC_KEYS_FILE = os.path.join(DATA_DIR, "cles_sources.json")
EMINES_NAME = "Mohammed VI Polytechnic University"  # EMINES est l'école de management industriel de l'UM6P


def _src_keys() -> dict:
    try:
        with open(SRC_KEYS_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return {k: str(v) for k, v in d.items() if k in ("scopus", "springer", "openalex") and v}
    except (OSError, ValueError):
        return {}


def _src_key(name: str) -> str:
    return _src_keys().get(name, "") or os.getenv({"scopus": "ELSEVIER_API_KEY", "springer": "SPRINGER_API_KEY", "openalex": "OPENALEX_API_KEY"}.get(name, "X_NONE"), "")


def src_keys_save(name: str, key: str):
    if name not in ("scopus", "springer", "openalex"):
        raise ValueError("Source inconnue.")
    key = key.strip()
    if key and not re.fullmatch(r"[\w\-]{16,80}", key):
        raise ValueError("Cette clé n'a pas le bon format : copiez-la entièrement depuis le site (sans espace).")
    d = _src_keys()
    if key:
        d[name] = key
    else:
        d.pop(name, None)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(SRC_KEYS_FILE, "w", encoding="utf-8") as f:
        json.dump(d, f)
    try:
        os.chmod(SRC_KEYS_FILE, 0o600)
    except OSError:
        pass


def src_status() -> dict:
    def mask(k):
        return (k[:4] + "…" + k[-3:]) if k else ""
    return {n: mask(_src_key(n)) for n in ("scopus", "springer", "openalex")}


def _default_sources() -> list:
    return ["openalex", "semantic", "arxiv", "hal"] + [n for n in ("scopus", "springer") if _src_key(n)]
VEILLE_FILE = os.path.join(DATA_DIR, "veille.json")
VEILLE_LOCK = threading.Lock()


def _fold(s: str) -> str:
    """minuscules sans accents"""
    return "".join(c for c in unicodedata.normalize("NFD", str(s).lower()) if unicodedata.category(c) != "Mn")


def _clean_doi(d) -> str:
    d = str(d or "").strip().lower()
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", d)
    return d.removeprefix("doi:").strip()


def _http_json(url: str, params: dict | None = None, headers: dict | None = None, timeout: int = 25):
    if url.startswith(OPENALEX_URL) and _src_key("openalex"):
        params = dict(params or {}, api_key=_src_key("openalex"))   # OpenAlex exige une clé gratuite depuis février 2026
    r = requests.get(url, params=params, headers=dict(PAPER_HEADERS, **(headers or {})), timeout=timeout)
    if r.status_code == 429:
        raise RuntimeError("limite de requêtes atteinte" + (" (OpenAlex limite les requêtes sans clé), réessayez plus tard" if url.startswith(OPENALEX_URL) else ", réessayez dans une minute"))
    if r.status_code in (401, 403):
        raise RuntimeError("accès refusé par la source" + (" (OpenAlex demande une clé gratuite)" if url.startswith(OPENALEX_URL) else ""))
    r.raise_for_status()
    return r


def _paper(**kw) -> dict:
    base = {"title": "", "authors": [], "institutions": [], "year": None, "date": "", "venue": "", "citations": None,
            "doi": "", "url": "", "abstract": "", "oa_url": "", "source": "", "oa_id": "", "rank": 0, "kind": "", "affil": ""}
    base.update(kw)
    f = _fold(" ".join(base["institutions"]) + " " + str(base.pop("affil_text", "")))
    base["affil"] = "EMINES" if ("emines" in f or "industrial management" in f) else ("UM6P" if ("um6p" in f or "mohammed vi polytechnic" in f or "polytechnique mohammed vi" in f) else "")
    base["title"] = re.sub(r"\s+", " ", str(base["title"] or "")).strip()
    base["abstract"] = re.sub(r"\s+", " ", str(base["abstract"] or "")).strip()
    if not base["url"] and base["doi"]:
        base["url"] = "https://doi.org/" + base["doi"]
    return base


# ---- OpenAlex (couvre aussi ce que Google Scholar référence : revues, éditeurs, preprints, citations) ----
OA_SELECT = "id,doi,title,type,publication_year,publication_date,cited_by_count,authorships,primary_location,abstract_inverted_index,open_access"


def _oa_abstract(inv) -> str:
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def _oa_work(w: dict, rank: int = 0) -> dict:
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    auths = w.get("authorships") or []
    insts = []
    for a in auths:
        for i in a.get("institutions") or []:
            n = i.get("display_name")
            if n and n not in insts:
                insts.append(n)
    raw_aff = " ".join(" ".join(a.get("raw_affiliation_strings") or []) for a in auths)
    return _paper(title=w.get("title") or w.get("display_name"), kind="Thèse" if w.get("type") == "dissertation" else "", affil_text=raw_aff,
                  authors=[(a.get("author") or {}).get("display_name", "") for a in auths][:8],
                  institutions=insts[:4], year=w.get("publication_year"), date=w.get("publication_date") or "",
                  venue=src.get("display_name") or "", citations=w.get("cited_by_count"), doi=_clean_doi(w.get("doi")),
                  url=loc.get("landing_page_url") or "", abstract=_oa_abstract(w.get("abstract_inverted_index")),
                  oa_url=(w.get("open_access") or {}).get("oa_url") or "", source="OpenAlex",
                  oa_id=str(w.get("id", "")).rsplit("/", 1)[-1], rank=rank)


def _oa_lookup(kind: str, name: str, n: int) -> str:
    r = _http_json(f"{OPENALEX_URL}/{kind}", {"search": name, "per-page": n, "select": "id,display_name"})
    ids = [str(x.get("id", "")).rsplit("/", 1)[-1] for x in r.json().get("results", [])]
    return "|".join(i for i in ids if i)


def _search_openalex(q: dict) -> list[dict]:
    params = {"per-page": q["limit"], "select": OA_SELECT}
    flt = []
    if q["query"]:
        params["search"] = q["query"]
    if q["year_from"]:
        flt.append(f"from_publication_date:{q['year_from']}-01-01")
    if q["year_to"]:
        flt.append(f"to_publication_date:{q['year_to']}-12-31")
    if q["min_citations"]:
        flt.append(f"cited_by_count:>{q['min_citations'] - 1}")
    if q["doi"]:
        flt.append("doi:https://doi.org/" + q["doi"])
    if q["doc_type"] == "these":
        flt.append("type:dissertation")
    if q["author"]:
        ids = _oa_lookup("authors", q["author"], 3)
        if not ids:
            return []
        flt.append("authorships.author.id:" + ids)
    if q["institution"]:
        ids = _oa_lookup("institutions", q["institution"], 2)
        if not ids:
            return []
        flt.append("authorships.institutions.id:" + ids)
    if flt:
        params["filter"] = ",".join(flt)
    if q["sort"] == "citations" or (not q["query"] and q["sort"] != "recent"):
        params["sort"] = "cited_by_count:desc"
    elif q["sort"] == "recent":
        params["sort"] = "publication_date:desc"
    data = _http_json(f"{OPENALEX_URL}/works", params).json()
    return [_oa_work(w, i) for i, w in enumerate(data.get("results", []))]


# ---- Semantic Scholar ----
S2_FIELDS = "title,year,authors,venue,citationCount,externalIds,abstract,url,openAccessPdf,publicationDate"


def _s2_item(p: dict, rank: int = 0) -> dict:
    return _paper(title=p.get("title"), authors=[a.get("name", "") for a in (p.get("authors") or [])][:8], year=p.get("year"),
                  date=p.get("publicationDate") or "", venue=p.get("venue") or "", citations=p.get("citationCount"),
                  doi=_clean_doi((p.get("externalIds") or {}).get("DOI")), url=p.get("url") or "",
                  abstract=p.get("abstract") or "", oa_url=(p.get("openAccessPdf") or {}).get("url") or "",
                  source="Semantic Scholar", rank=rank)


def _search_semantic(q: dict) -> list[dict]:
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.getenv("S2_API_KEY") else {}
    if q["doi"] and not q["query"]:
        r = _http_json(f"{S2_URL}/graph/v1/paper/DOI:{q['doi']}", {"fields": S2_FIELDS}, headers)
        return [_s2_item(r.json())]
    query = q["query"] or q["author"]
    if not query:
        return []
    params = {"query": query, "limit": q["limit"], "fields": S2_FIELDS}
    if q["year_from"] or q["year_to"]:
        params["year"] = f"{q['year_from'] or ''}-{q['year_to'] or ''}"
    if q["min_citations"]:
        params["minCitationCount"] = q["min_citations"]
    items = [_s2_item(p, i) for i, p in enumerate(_http_json(f"{S2_URL}/graph/v1/paper/search", params, headers).json().get("data", []))]
    if q["author"] and q["query"]:
        a = _fold(q["author"])
        items = [p for p in items if any(a in _fold(x) for x in p["authors"])]
    return items


# ---- arXiv ----
_ATOM = "{http://www.w3.org/2005/Atom}"


def _search_arxiv(q: dict) -> list[dict]:
    parts = [f"all:{w}" for w in re.findall(r"[\w-]+", q["query"])[:8]]
    if q["author"]:
        parts += [f"au:{w}" for w in re.findall(r"\w+", q["author"])[-1:]]
    if q["year_from"] or q["year_to"]:
        parts.append(f"submittedDate:[{q['year_from'] or 1991}01010000 TO {q['year_to'] or 2100}12312359]")
    if not parts:
        return []
    params = {"search_query": " AND ".join(parts), "start": 0, "max_results": q["limit"],
              "sortBy": "submittedDate" if q["sort"] == "recent" else "relevance", "sortOrder": "descending"}
    root = ET.fromstring(_http_json(ARXIV_URL, params).content)
    out = []
    for i, e in enumerate(root.findall(_ATOM + "entry")):
        txt = lambda tag: (e.findtext(_ATOM + tag) or "").strip()
        link = ""
        pdf = ""
        for l in e.findall(_ATOM + "link"):
            if l.get("title") == "pdf":
                pdf = l.get("href", "")
            elif l.get("rel") == "alternate":
                link = l.get("href", "")
        date = txt("published")[:10]
        doi = e.findtext("{http://arxiv.org/schemas/atom}doi") or ""
        out.append(_paper(title=txt("title"), authors=[(a.findtext(_ATOM + "name") or "").strip() for a in e.findall(_ATOM + "author")][:8],
                          year=int(date[:4]) if date[:4].isdigit() else None, date=date, venue="arXiv (preprint)",
                          doi=_clean_doi(doi), url=link or txt("id"), abstract=txt("summary"), oa_url=pdf,
                          source="arXiv", rank=i))
    return out



def _kw_words(text: str, n: int) -> list[str]:
    return list(dict.fromkeys(re.findall(r"[\w-]{3,}", text)))[:n]


def _search_hal(q: dict) -> list[dict]:
    words = _kw_words(q["query"], 10)
    if not (words or q["author"] or q["institution"]):
        return []
    fl = "halId_s,title_s,authFullName_s,producedDateY_i,uri_s,abstract_s,docType_s,structName_s,doiId_s,journalTitle_s,files_s"

    def run(n):
        parts = []
        if words:
            parts.append("(" + " AND ".join(words[:n]) + ")")
        if q["author"]:
            parts.append('authFullName_t:"' + q["author"].replace('"', "") + '"')
        if q["institution"]:
            parts.append('"' + q["institution"].replace('"', "") + '"')
        params = {"q": " AND ".join(parts), "rows": q["limit"], "fl": fl, "wt": "json"}
        fq = []
        if q["doc_type"] == "these":
            fq.append("docType_s:THESE")
        if q["year_from"] or q["year_to"]:
            fq.append(f"producedDateY_i:[{q['year_from'] or 1900} TO {q['year_to'] or 2100}]")
        if fq:
            params["fq"] = fq
        if q["sort"] == "recent":
            params["sort"] = "producedDate_tdate desc"
        return _http_json(HAL_URL, params).json().get("response", {}).get("docs", [])
    docs = run(min(4, max(1, len(words))))
    if not docs and len(words) > 2:
        docs = run(2)
    out = []
    for i, d in enumerate(docs):
        one = lambda k: (d.get(k) or [""])[0] if isinstance(d.get(k), list) else (d.get(k) or "")
        files = d.get("files_s") or []
        out.append(_paper(title=one("title_s"), authors=(d.get("authFullName_s") or [])[:8], year=d.get("producedDateY_i"),
                          venue=one("journalTitle_s") or ("Thèse (HAL)" if d.get("docType_s") == "THESE" else "HAL"),
                          doi=_clean_doi(one("doiId_s")), url=d.get("uri_s") or "", abstract=one("abstract_s"),
                          oa_url=files[0] if files else "", source="HAL", rank=i, kind="Thèse" if d.get("docType_s") == "THESE" else "",
                          affil_text=" ".join(d.get("structName_s") or [])))
    return out


def _search_scopus(q: dict) -> list[dict]:
    key = _src_key("scopus")
    if not key:
        raise RuntimeError("clé gratuite Elsevier à ajouter (onglet « Thèses EMINES », section Clés des sites)")
    words = _kw_words(q["query"], 5)
    parts = []
    if words:
        parts.append("TITLE-ABS-KEY(" + " AND ".join(words) + ")")
    if q["author"]:
        parts.append("AUTH(" + q["author"].replace('"', "").replace("(", "").replace(")", "") + ")")
    if q["institution"]:
        parts.append('AFFIL("' + q["institution"].replace('"', "") + '")')
    if q["doi"]:
        parts.append("DOI(" + q["doi"] + ")")
    if q["year_from"]:
        parts.append(f"PUBYEAR > {q['year_from'] - 1}")
    if q["year_to"]:
        parts.append(f"PUBYEAR < {q['year_to'] + 1}")
    if not parts:
        return []
    params = {"query": " AND ".join(parts), "count": min(q["limit"], 25)}
    if q["sort"] == "citations":
        params["sort"] = "-citedby-count"
    elif q["sort"] == "recent":
        params["sort"] = "-coverDate"
    data = _http_json(SCOPUS_URL, params, {"X-ELS-APIKey": key, "Accept": "application/json"}).json()
    out = []
    for i, e in enumerate(data.get("search-results", {}).get("entry", [])):
        if e.get("error"):
            continue
        date = e.get("prism:coverDate") or ""
        cites = e.get("citedby-count")
        out.append(_paper(title=e.get("dc:title"), authors=[e.get("dc:creator", "")] if e.get("dc:creator") else [],
                          year=int(date[:4]) if date[:4].isdigit() else None, date=date, venue=e.get("prism:publicationName") or "",
                          citations=int(cites) if str(cites).isdigit() else None, doi=_clean_doi(e.get("prism:doi")),
                          abstract=e.get("dc:description") or "", source="Scopus",
                          affil_text=" ".join(a.get("affilname", "") for a in e.get("affiliation", []) if isinstance(a, dict)), rank=i))
    return out


def _search_springer(q: dict) -> list[dict]:
    key = _src_key("springer")
    if not key:
        raise RuntimeError("clé gratuite Springer Nature à ajouter (onglet « Thèses EMINES », section Clés des sites)")
    words = _kw_words(q["query"], 6)
    parts = []
    if words:
        parts.append(" ".join(words))
    if q["author"]:
        parts.append('name:"' + q["author"].replace('"', "") + '"')
    if q["institution"]:
        parts.append('orgname:"' + q["institution"].replace('"', "") + '"')
    if q["doi"]:
        parts.append("doi:" + q["doi"])
    if not parts:
        return []
    data = _http_json(SPRINGER_URL, {"q": " ".join(parts), "p": min(q["limit"], 25), "api_key": key}).json()
    out = []
    for i, r in enumerate(data.get("records", [])):
        date = r.get("publicationDate") or ""
        urls = [u.get("value", "") for u in r.get("url", []) if isinstance(u, dict)]
        y = int(date[:4]) if date[:4].isdigit() else None
        if (q["year_from"] and y and y < q["year_from"]) or (q["year_to"] and y and y > q["year_to"]):
            continue
        out.append(_paper(title=r.get("title"), authors=[c.get("creator", "") if isinstance(c, dict) else str(c) for c in r.get("creators", [])][:8],
                          year=y, date=date, venue=r.get("publicationName") or "", doi=_clean_doi(r.get("doi")),
                          url=urls[0] if urls else "", abstract=r.get("abstract") or "", source="Springer Nature", rank=i))
    return out


def _lookup_crossref(doi: str) -> list[dict]:
    m = _http_json(f"{CROSSREF_URL}/works/{doi}").json().get("message", {})
    dp = ((m.get("issued") or {}).get("date-parts") or [[None]])[0]
    return [_paper(title=(m.get("title") or [""])[0], authors=[f"{a.get('given', '')} {a.get('family', '')}".strip() for a in m.get("author", [])][:8],
                   year=dp[0], venue=(m.get("container-title") or [""])[0], citations=m.get("is-referenced-by-count"),
                   doi=_clean_doi(m.get("DOI") or doi), url=m.get("URL") or "", abstract=re.sub(r"<[^>]+>", "", m.get("abstract") or ""),
                   source="Crossref")]


# ---- orchestration ----
def _paper_key(p: dict) -> str:
    return p["doi"] or re.sub(r"\W+", "", _fold(p["title"]))[:80]


def _clean_query(raw: dict) -> dict:
    def s(k, n=200):
        return str(raw.get(k) or "").strip()[:n]

    def i(k, lo, hi):
        try:
            v = int(raw.get(k) or 0)
        except (TypeError, ValueError):
            return 0
        return v if lo <= v <= hi else 0
    sources = [x for x in (raw.get("sources") or _default_sources()) if x in SOURCE_NAMES] or _default_sources()
    limit = i("limit", 1, 30) or 12
    return {"query": s("query"), "author": s("author", 100), "institution": s("institution", 120), "doi": _clean_doi(s("doi", 120)),
            "year_from": i("year_from", 1900, 2100), "year_to": i("year_to", 1900, 2100), "min_citations": i("min_citations", 0, 1000000),
            "sort": raw.get("sort") if raw.get("sort") in ("citations", "recent") else "relevance", "sources": sources, "limit": limit,
            "doc_type": "these" if raw.get("doc_type") == "these" else ""}


def search_papers(raw: dict) -> dict:
    q = _clean_query(raw)
    if not (q["query"] or q["author"] or q["doi"] or q["institution"]):
        return {"papers": [], "errors": {}, "notes": [], "error": "Saisissez au moins un sujet, un auteur, une université ou un DOI."}
    errors, notes, jobs = {}, [], {}
    funcs = {"openalex": _search_openalex, "semantic": _search_semantic, "arxiv": _search_arxiv, "hal": _search_hal,
             "scopus": _search_scopus, "springer": _search_springer}
    for src in q["sources"]:
        if q["doc_type"] == "these" and src not in ("openalex", "hal"):
            continue
        if src == "arxiv" and (q["min_citations"] or q["institution"] or q["doi"] or not q["query"] and not q["author"]):
            notes.append("arXiv ignoré pour cette recherche (pas de citations, d'université ni de DOI disponibles sur arXiv).")
            continue
        if src == "semantic" and q["institution"]:
            notes.append("Semantic Scholar ignoré : il ne permet pas de filtrer par université (OpenAlex le fait).")
            continue
        jobs[src] = funcs[src]
    results: dict[str, list] = {}

    def run(src):
        try:
            return src, jobs[src](q), None
        except requests.ConnectionError:
            return src, [], "pas de connexion à internet"
        except requests.Timeout:
            return src, [], "la source met trop de temps à répondre"
        except Exception as e:  # une source en panne ne bloque pas les autres
            return src, [], str(e)[:140] or e.__class__.__name__
    if jobs:
        with ThreadPoolExecutor(len(jobs)) as ex:
            for src, items, err in ex.map(run, list(jobs)):
                results[src] = items
                if err:
                    errors[SOURCE_NAMES[src]] = err
    if q["doi"] and not any(results.values()):
        try:
            results["crossref"] = _lookup_crossref(q["doi"])
        except Exception as e:
            errors["Crossref"] = str(e)[:100]
    merged: dict[str, dict] = {}
    for src in ("openalex", "hal", "scopus", "springer", "semantic", "arxiv", "crossref"):
        for p in results.get(src, []):
            k = _paper_key(p)
            if not k:
                continue
            if k in merged:
                m = merged[k]
                for f in ("abstract", "oa_url", "venue", "doi", "url", "date", "kind", "affil"):
                    if not m[f] and p[f]:
                        m[f] = p[f]
                if m["citations"] is None and p["citations"] is not None:
                    m["citations"] = p["citations"]
                if not m["oa_id"] and p["oa_id"]:
                    m["oa_id"] = p["oa_id"]
                if p["source"] not in m["source"]:
                    m["source"] += ", " + p["source"]
                m["rank"] = min(m["rank"], p["rank"])
            else:
                merged[k] = p
    papers = list(merged.values())
    if q["author"] and q["query"]:
        pass
    if q["year_from"] or q["year_to"]:
        papers = [p for p in papers if not p["year"] or ((not q["year_from"] or p["year"] >= q["year_from"]) and (not q["year_to"] or p["year"] <= q["year_to"]))]
    if q["min_citations"]:
        papers = [p for p in papers if p["citations"] is None or p["citations"] >= q["min_citations"]]
    if q["sort"] == "citations":
        papers.sort(key=lambda p: -(p["citations"] if p["citations"] is not None else -1))
    elif q["sort"] == "recent":
        papers.sort(key=lambda p: p["date"] or str(p["year"] or 0), reverse=True)
    else:
        papers.sort(key=lambda p: p["rank"])
    return {"papers": papers[:q["limit"] * 2], "errors": errors, "notes": notes}


def similar_papers(raw: dict) -> dict:
    doi, oa_id, title = _clean_doi(raw.get("doi")), str(raw.get("oa_id") or "")[:30], str(raw.get("title") or "")[:300]
    errors, papers = {}, []
    try:
        ident = oa_id if re.fullmatch(r"W\d+", oa_id) else ("doi:" + doi if doi else "")
        if ident:
            w = _http_json(f"{OPENALEX_URL}/works/{ident}", {"select": "id,related_works"}).json()
            rel = [str(u).rsplit("/", 1)[-1] for u in (w.get("related_works") or [])][:10]
            if rel:
                data = _http_json(f"{OPENALEX_URL}/works", {"filter": "openalex:" + "|".join(rel), "per-page": 10, "select": OA_SELECT}).json()
                papers = [_oa_work(x, i) for i, x in enumerate(data.get("results", []))]
    except Exception as e:
        errors["OpenAlex"] = str(e)[:120]
    if not papers and title:  # à défaut : articles proches par le titre
        res = search_papers({"query": title, "limit": 10, "sources": ["openalex", "semantic"]})
        key = _paper_key(_paper(title=title, doi=doi))
        papers = [p for p in res["papers"] if _paper_key(p) != key][:10]
        errors.update(res["errors"])
    return {"papers": papers, "errors": errors}


SYNTH_PROMPT = """Voici une liste d'articles scientifiques trouvés pour le sujet « {topic} » (titre, année, citations, résumé).
Rédige en français une SYNTHÈSE structurée de 250 mots maximum avec exactement ces titres :
1. Tendances principales
2. Méthodes et données les plus fréquentes
3. Lacunes ou désaccords visibles
4. Articles à lire en priorité (2 à 3, avec titre et année)
Règles : n'utilise que les informations ci-dessous ; si un résumé manque, ne devine pas ; n'invente aucun chiffre ni aucune référence.

ARTICLES :
{text}"""


def papers_synthesis(topic: str, papers: list) -> str:
    rows = []
    for i, p in enumerate(papers[:8], 1):
        rows.append(f"{i}. {str(p.get('title', ''))[:200]} ({p.get('year') or 's.d.'}, {p.get('citations') if p.get('citations') is not None else '?'} citations)\n"
                    f"   Résumé : {str(p.get('abstract') or 'non disponible')[:550]}")
    if not rows:
        raise ValueError("Aucun article à synthétiser.")
    return call_qwen(SYNTH_PROMPT.format(topic=str(topic)[:150] or "recherche", text="\n".join(rows)), max_tokens=650)


# ---- veille : sujets suivis ----
def _veille_load() -> dict:
    try:
        with open(VEILLE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _veille_save(data: dict):
    os.makedirs(os.path.dirname(VEILLE_FILE), exist_ok=True)
    tmp = VEILLE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, VEILLE_FILE)


def veille_list(email: str) -> list:
    with VEILLE_LOCK:
        return [{k: v for k, v in t.items() if k != "seen"} | {"n_seen": len(t.get("seen", []))} for t in _veille_load().get(email, [])]


def veille_add(email: str, raw: dict) -> dict:
    q = _clean_query(raw)
    if not q["query"]:
        raise ValueError("Saisissez d'abord le sujet à suivre (champ « Sujet »).")
    topic = {"id": secrets.token_hex(6), "name": str(raw.get("name") or q["query"])[:80], "params": {k: q[k] for k in ("query", "author", "institution", "year_from", "year_to", "min_citations", "sources", "doc_type")},
             "created": time.time(), "last_check": 0, "seen": []}
    with VEILLE_LOCK:
        data = _veille_load()
        topics = data.setdefault(email, [])
        if len(topics) >= 12:
            raise ValueError("12 sujets suivis au maximum : supprimez-en un.")
        topics.append(topic)
        _veille_save(data)
    return {k: v for k, v in topic.items() if k != "seen"}


def veille_delete(email: str, tid: str):
    with VEILLE_LOCK:
        data = _veille_load()
        data[email] = [t for t in data.get(email, []) if t["id"] != tid]
        _veille_save(data)


def veille_check(email: str, tid: str) -> dict:
    with VEILLE_LOCK:
        topic = next((t for t in _veille_load().get(email, []) if t["id"] == tid), None)
    if not topic:
        raise ValueError("Sujet introuvable.")
    this_year = time.localtime().tm_year
    params = dict(topic["params"], sort="recent", limit=15, year_from=max(topic["params"].get("year_from") or 0, this_year - 1))
    res = search_papers(params)
    seen, first = set(topic.get("seen", [])), not topic.get("seen")
    new = [p for p in res["papers"] if _paper_key(p) not in seen]
    if first:
        new = new[:8]
    with VEILLE_LOCK:
        data = _veille_load()
        for t in data.get(email, []):
            if t["id"] == tid:
                t["seen"] = (t.get("seen", []) + [_paper_key(p) for p in res["papers"]])[-600:]
                t["last_check"] = time.time()
        _veille_save(data)
    return {"papers": new, "errors": res["errors"], "notes": res["notes"], "first": first, "total_checked": len(res["papers"])}

# ==========================================================================
# INDEX DES THÈSES EMINES : « une piste comme celle-ci existe-t-elle déjà ? »
# ==========================================================================
import math

THESES_DIR = os.path.join(DATA_DIR, "Theses_EMINES")
THESES_INDEX = os.path.join(THESES_DIR, "index.json")
THESIS_LOCK = threading.RLock()
THESIS_STATE = {"running": False, "done": 0, "total": 0, "current": "", "errors": {}}
_TINDEX: dict = {}  # nom de fichier -> {"size","mtime","title","chunks":[...]}
_TBM25: dict = {}   # structure de recherche (reconstruite à chaque modification)
_FR_EN = {  # petit pont français <-> anglais pour retrouver des thèses rédigées dans l'autre langue
    "gisement": "deposit", "gisements": "deposits", "minerai": "ore", "mine": "mining", "minier": "mining", "flottation": "flotation",
    "broyage": "grinding", "lixiviation": "leaching", "eau": "water", "energie": "energy", "optimisation": "optimization",
    "modelisation": "modeling", "simulation": "simulation", "apprentissage": "learning", "reseau": "network", "reseaux": "networks",
    "chaine": "chain", "logistique": "logistics", "approvisionnement": "supply", "sol": "soil", "roche": "rock", "stabilite": "stability",
    "pente": "slope", "talus": "slope", "forage": "drilling", "explosif": "blasting", "dechets": "waste", "recyclage": "recycling",
    "solaire": "solar", "hydrogene": "hydrogen", "batterie": "battery", "phosphate": "phosphate", "carbone": "carbon",
}
_EN_FR = {v: k for k, v in _FR_EN.items()}


def _thesis_terms(text: str) -> list[str]:
    ws = _words(text)
    extra = []
    for w in ws:
        if w in _FR_EN:
            extra.append(_FR_EN[w])
        elif w in _EN_FR:
            extra.append(_EN_FR[w])
    return ws + extra


def _guess_title(text: str, fallback: str) -> str:
    for line in text.split("\n")[:40]:
        line = line.strip()
        if 25 <= len(line) <= 200 and not re.search(r"(universit|royaume|ecole|école|mines|thèse de|these de|mémoire|memoire)", line.lower()[:30]):
            return line
    return fallback


def _bm25_build():
    docs, df, names = [], Counter(), []
    for name, t in _TINDEX.items():
        for i, c in enumerate(t["chunks"]):
            toks = _thesis_terms(c)
            tf = Counter(toks)
            docs.append((name, i, tf, len(toks) or 1))
            df.update(tf.keys())
    n = len(docs)
    _TBM25.clear()
    _TBM25.update({"docs": docs, "df": df, "n": n, "avg": (sum(d[3] for d in docs) / n) if n else 1})


def _thesis_load():
    with THESIS_LOCK:
        try:
            with open(THESES_INDEX, encoding="utf-8") as f:
                data = json.load(f)
            _TINDEX.clear()
            _TINDEX.update({k: v for k, v in data.items() if isinstance(v, dict) and isinstance(v.get("chunks"), list)})
        except (OSError, ValueError):
            _TINDEX.clear()
        _bm25_build()


def _thesis_save():
    os.makedirs(THESES_DIR, exist_ok=True)
    tmp = THESES_INDEX + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_TINDEX, f, ensure_ascii=False)
    os.replace(tmp, THESES_INDEX)


def thesis_files() -> list[str]:
    try:
        return sorted(f for f in os.listdir(THESES_DIR) if f.lower().endswith(".pdf"))
    except OSError:
        return []


def _thesis_worker():
    try:
        tried: set = set()
        with THESIS_LOCK:
            THESIS_STATE.update(total=0, done=0, errors={})
        while True:  # reprend la liste tant que de nouvelles thèses arrivent pendant la lecture
            files = thesis_files()
            with THESIS_LOCK:
                for gone in [k for k in _TINDEX if k not in files]:
                    _TINDEX.pop(gone)
                todo = []
                for f in files:
                    if f in tried:
                        continue
                    st = os.stat(os.path.join(THESES_DIR, f))
                    old = _TINDEX.get(f)
                    if not old or old.get("size") != st.st_size or old.get("mtime") != int(st.st_mtime):
                        todo.append(f)
                THESIS_STATE["total"] += len(todo)
            if not todo:
                break
            for f in todo:
                tried.add(f)
                with THESIS_LOCK:
                    THESIS_STATE["current"] = f
                p = os.path.join(THESES_DIR, f)
                try:
                    text = extract_text_from_pdf(p)
                    chunks = split_text(text, 1200)
                    st = os.stat(p)
                    with THESIS_LOCK:
                        _TINDEX[f] = {"size": st.st_size, "mtime": int(st.st_mtime), "title": _guess_title(text, os.path.splitext(f)[0]), "chunks": chunks}
                        _thesis_save()
                        _bm25_build()
                except (Exception, SystemExit) as e:
                    with THESIS_LOCK:
                        THESIS_STATE["errors"][f] = (str(e) or e.__class__.__name__)[:140]
                with THESIS_LOCK:
                    THESIS_STATE["done"] += 1
        with THESIS_LOCK:
            _thesis_save()
            _bm25_build()
    finally:
        with THESIS_LOCK:
            THESIS_STATE.update(running=False, current="")


def thesis_reindex():
    with THESIS_LOCK:
        if THESIS_STATE["running"]:
            return
        THESIS_STATE["running"] = True
    threading.Thread(target=_thesis_worker, daemon=True).start()


def thesis_status() -> dict:
    with THESIS_LOCK:
        files = [{"name": f, "title": (_TINDEX.get(f) or {}).get("title", ""), "chunks": len((_TINDEX.get(f) or {}).get("chunks", [])),
                  "indexed": f in _TINDEX, "error": THESIS_STATE["errors"].get(f, "")} for f in thesis_files()]
        return {"files": files, "count": sum(1 for f in files if f["indexed"]), "chunks": _TBM25.get("n", 0),
                "running": THESIS_STATE["running"], "done": THESIS_STATE["done"], "total": THESIS_STATE["total"],
                "current": THESIS_STATE["current"], "dir": THESES_DIR}


def thesis_save_pdf(name: str, raw: bytes) -> str:
    os.makedirs(THESES_DIR, exist_ok=True)
    base = os.path.basename(name)
    path = os.path.join(THESES_DIR, base)
    n = 1
    while os.path.exists(path):
        n += 1
        path = os.path.join(THESES_DIR, f"{os.path.splitext(base)[0]} ({n}).pdf")
    with open(path, "wb") as f:
        f.write(raw)
    return os.path.basename(path)


def thesis_delete(name: str):
    path = os.path.join(THESES_DIR, os.path.basename(name))
    if os.path.isfile(path) and path.lower().endswith(".pdf"):
        os.remove(path)
    with THESIS_LOCK:
        _TINDEX.pop(os.path.basename(name), None)
        _thesis_save()
        _bm25_build()


def thesis_search(query: str, per_thesis: int = 3, top: int = 5) -> list[dict]:
    """Classe les thèses par proximité avec la requête (BM25 sur les passages)."""
    with THESIS_LOCK:
        if not _TBM25.get("n"):
            return []
        q = list(dict.fromkeys(_thesis_terms(query)))[:40]
        if not q:
            return []
        n, avg, df, docs = _TBM25["n"], _TBM25["avg"], _TBM25["df"], _TBM25["docs"]
        scored = []
        need = 1 if len(q) <= 2 else 2
        for name, i, tf, ln in docs:
            hit = [w for w in q if w in tf]
            if len(hit) < need:
                continue
            s = 0.0
            for w in hit:
                idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * (tf[w] * 2.2) / (tf[w] + 1.2 * (0.25 + 0.75 * ln / avg))
            scored.append((s, name, i, len(hit)))
        scored.sort(reverse=True)
        by: dict[str, dict] = {}
        for s, name, i, nh in scored:
            t = by.setdefault(name, {"name": name, "title": _TINDEX[name]["title"], "score": 0.0, "passages": [], "terms": 0})
            if len(t["passages"]) < per_thesis:
                t["passages"].append({"text": _TINDEX[name]["chunks"][i], "score": round(s, 2)})
                t["score"] += s
                t["terms"] = max(t["terms"], nh)
        res = sorted(by.values(), key=lambda t: -t["score"])[:top]
        for t in res:
            t["score"] = round(t["score"], 2)
        return res


LEAD_PROMPT = """Un chercheur propose cette piste / ce sujet de recherche :
« {query} »

Voici des travaux de chercheurs EMINES / UM6P (thèses et articles) trouvés automatiquement dans des bases scientifiques, ainsi que d'éventuels extraits de thèses EMINES locales. Seuls le titre, le résumé ou l'extrait sont connus. Réponds en français, en 200 mots maximum, avec exactement ces trois titres :
**Verdict** : une seule de ces trois réponses — « Piste déjà traitée », « Piste partiellement traitée » ou « Piste non trouvée dans les travaux EMINES consultés ».
**Ce qui existe** : pour chaque travail réellement pertinent, son numéro entre crochets (ex. [2]), son titre, son année et en une phrase ce qu'il couvre de cette piste. Chaque information doit être suivie du numéro [n] de son travail ; le site d'origine sera ajouté automatiquement.
**Ce qui reste ouvert** : ce que la piste propose et que ces travaux ne couvrent pas (à vérifier en lisant les textes complets).
Règles strictes : n'utilise QUE les éléments ci-dessous ; ignore ceux qui ne traitent pas vraiment le sujet ; n'invente aucun travail, auteur ni résultat ; ne dis « déjà traitée » que si le titre ou le résumé le montre clairement.

TRAVAUX TROUVÉS :
{text}"""

_GENERIC = {"etude", "analyse", "approche", "methode", "modele", "systeme", "application", "cette", "piste", "theses", "these", "emines",
            "existe", "deja", "dans", "travail", "travaux", "recherche", "sujet", "utilisation", "using", "based", "study", "analysis",
            "approach", "method", "model", "system", "avec", "pour", "comme", "entre", "projet", "propose", "proposer", "idee"}


def _lead_keywords(text: str, n: int = 7) -> list[str]:
    cnt = Counter(w for w in _words(text) if w not in _GENERIC)
    first = {}
    for pos, w in enumerate(_words(text)):
        first.setdefault(w, pos)
    return [w for w, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], -len(kv[0]), first[kv[0]]))[:n]]


def emines_search(text: str) -> dict:
    """Cherche automatiquement les thèses / travaux EMINES-UM6P dans les bases scientifiques."""
    kws = _lead_keywords(text, 7)
    if not kws:
        return {"docs": [], "errors": {}, "sources": [], "keywords": []}
    bridged = [(_FR_EN.get(w) or _EN_FR.get(w) or w) for w in kws]
    base = {"institution": EMINES_NAME, "limit": 10}
    srcs = ["openalex", "hal"] + [n for n in ("scopus", "springer") if _src_key(n)]
    jobs = [dict(base, query=" ".join(kws), sources=srcs), dict(base, query=" ".join(kws[:5]), sources=["openalex", "hal"], doc_type="these")]
    if bridged != kws:
        jobs.append(dict(base, query=" ".join(bridged), sources=["openalex"]))
    errors, merged = {}, {}
    with ThreadPoolExecutor(len(jobs)) as ex:
        for res in ex.map(search_papers, jobs):
            errors.update(res.get("errors", {}))
            for pp in res.get("papers", []):
                key = _paper_key(pp)
                if key in merged:
                    m = merged[key]
                    for f in ("abstract", "url", "oa_url", "kind", "affil"):
                        if not m[f] and pp[f]:
                            m[f] = pp[f]
                    if pp["source"] not in m["source"]:
                        m["source"] += ", " + pp["source"]
                else:
                    merged[key] = pp
    terms = set(kws) | set(bridged)
    need = 1 if len(kws) <= 2 else 2
    scored = []
    for pp in merged.values():
        hit = terms & set(_thesis_terms(pp["title"] + " " + pp["abstract"]))
        if len(hit) < need:
            continue
        scored.append((len(hit) + (0.6 if pp["kind"] == "Thèse" else 0) + (0.4 if pp["affil"] == "EMINES" else 0.2 if pp["affil"] else 0), pp))
    scored.sort(key=lambda t: -t[0])
    docs = [pp for _, pp in scored[:8]]
    used = [SOURCE_NAMES[x] for x in srcs]
    return {"docs": docs, "errors": errors, "sources": used, "keywords": kws}


def thesis_check(query: str, extra: str = "") -> dict:
    query = str(query or "").strip()[:1500]
    if not query and not extra:
        raise ValueError("Décrivez la piste ou le sujet à vérifier.")
    on = emines_search(query + "\n" + extra[:1800])
    docs, errors = on["docs"], on["errors"]
    st = thesis_status()
    hits = thesis_search(query + " " + extra[:600]) if st["count"] else []
    where = ", ".join(on["sources"]) + (f" et {st['count']} thèse(s) locale(s)" if st["count"] else "")
    if not docs and not hits:
        if len(errors) >= len(on["sources"]) and on["sources"]:
            msg = "Je n'ai pas pu joindre les sites de recherche (" + "; ".join(f"{k} : {v}" for k, v in list(errors.items())[:3]) + "). Vérifiez la connexion internet puis réessayez."
        else:
            msg = (f"**Verdict** : Piste non trouvée dans les travaux EMINES consultés ({where}).\n\nAucun titre ni résumé de chercheur EMINES / UM6P ne correspond aux termes de cette piste. "
                   "Cela ne prouve pas qu'elle est nouvelle : les textes complets et les thèses non publiées en ligne ne sont pas consultés.")
        return {"verdict": msg, "hits": [], "docs": [], "errors": errors, "sources": on["sources"], "indexed": st["count"]}
    blocks, used, n, refs = [], 0, 0, []
    cap = 3200 if get_engine() == "local" else 6000
    for d in docs[:7]:
        if used > cap:
            break
        n += 1
        refs.append(f"[{n}] {d['title'][:120]} ({d['year'] or 's.d.'}) — site : {d['source']}" + (f" — {d['url']}" if d.get("url") else (f" — https://doi.org/{d['doi']}" if d.get("doi") else "")))
        blocks.append(f"[{n}] ({d['kind'] or 'Article'} · {d['source']} · {d['year'] or 's.d.'} · {d['affil'] or 'affiliation non précisée'}) {d['title'][:180]}\n    Auteurs : {', '.join(d['authors'][:3])}\n    Résumé : {(d['abstract'] or 'non disponible')[:480]}")
        used += min(len(d["abstract"]), 480) + 200
    for h in hits[:2]:
        if used > cap:
            break
        n += 1
        refs.append(f"[{n}] {h['title'][:120]} — thèse EMINES ajoutée sur cet ordinateur (fichier : {h['name']})")
        blocks.append(f"[{n}] (Thèse EMINES locale · {h['name']}) {h['passages'][0]['text'][:700]}")
        used += 700
    try:
        verdict = call_qwen(LEAD_PROMPT.format(query=(query or extra)[:600], text="\n".join(blocks)), max_tokens=560)
    except (Exception, SystemExit) as e:
        verdict = "Le moteur d'IA n'a pas pu rédiger le verdict (" + (str(e) or "erreur")[:90] + "). Voici néanmoins les travaux les plus proches."
    verdict = verdict.strip() + "\n\n**Sources (où chaque information a été trouvée) :**\n" + "\n".join(refs) + "\nSeuls les titres et résumés ont été lus : ouvrez le lien pour lire le travail complet."
    return {"verdict": verdict, "hits": hits, "docs": docs, "errors": errors, "sources": on["sources"], "indexed": st["count"]}


def _lead_text_from_files(ids: list) -> str:
    for fid in ids:
        if fid in UPLOADS and os.path.isfile(UPLOADS[fid]) and UPLOADS[fid].lower().endswith(".pdf"):
            try:
                if fid not in CHAT_CHUNKS:
                    CHAT_CHUNKS[fid] = split_text(extract_text_from_pdf(UPLOADS[fid]), 1500)
                return "".join(CHAT_CHUNKS[fid][:2])[:2500]
            except (Exception, SystemExit) as e:
                raise ValueError("Lecture du PDF impossible : " + (str(e) or "erreur"))
    return ""

# ---------- questions sur une personne / un auteur : réponse vérifiée dans OpenAlex et HAL (jamais inventée) ----------
_NAME_STOP = {"il", "elle", "a", "est", "fait", "dans", "sur", "pour", "et", "qui", "que", "ont", "sont", "avec", "en", "de", "du", "des", "la", "le", "les",
              "un", "une", "au", "aux", "ce", "cette", "ces", "mon", "ma", "notre", "son", "sa", "ses", "d", "l", "ecrit", "publie", "travaille", "enseigne",
              "etait", "etudie", "a-t-il", "est-il", "est-elle", "existe", "peut", "dit", "donne", "fin", "master", "licence", "doctorat", "stage",
              "projet", "cours", "etude", "etudes", "sujet", "theme", "type", "genre", "domaine", "annee", "cycle", "ecole", "universite", "mines"}
_TITLES = r"(?:pr\.?|prof\.?|professeur|professeure|dr\.?|docteur|chercheur|chercheuse|monsieur|madame|mr\.?|mme\.?)"
_NAME = r"([a-z][a-z'\-]+(?: [a-z][a-z'\-]+){0,2})"
_AUTHOR_PATTERNS = [
    r"\bqui (?:est|etait|sont) (?:le |la |l')?(?:" + _TITLES + r"\s+)?" + _NAME,
    r"\b(?:theses?|publications?|articles?|travaux|recherches?|livres?|ecrits?|memoires?) (?:de |d'|du |par |ecrits? par )(?:" + _TITLES + r"\s+)?" + _NAME,
    r"\b(?:connais[- ]tu|parle[- ]moi d[e']|informations? (?:sur|a propos d[e'])|que sais[- ]tu d[e']|renseigne[- ]moi sur) ?(?:" + _TITLES + r"\s+)?" + _NAME,
    r"\b(?:" + _TITLES + r")\s+" + _NAME,
    r"^" + _NAME + r" (?:il|elle) (?:fait|a|ecrit|publie|est|travaille)\b",
]


def _author_query(text: str) -> str:
    f = _fold(text).strip()
    if not re.search(r"\b(these|theses|publi|article|livre|auteur|chercheu|prof|docteur|dr|pr|qui est|connais|parle[- ]moi|informations?|travaux|memoire|ecrit)", f):
        return ""
    for pat in _AUTHOR_PATTERNS:
        m = re.search(pat, f)
        if not m:
            continue
        toks = []
        for t in m.group(1).split():
            if t in _NAME_STOP or "'" in t:
                break
            toks.append(t)
        if not toks or any(len(t) < 3 for t in toks) or toks[0] in _GENERIC:
            continue
        if len(toks) == 1:  # un seul mot : seulement s'il est écrit avec une majuscule dans la question
            if not re.search(r"\b" + re.escape(toks[0][:1].upper() + toks[0][1:]) + r"\b", unicodedata.normalize("NFD", text).encode("ascii", "ignore").decode()):
                continue
        return " ".join(toks)
    return ""


def author_lookup(name: str) -> str:
    """Profil d'un chercheur + ses thèses, d'après OpenAlex et HAL. Aucun texte n'est généré par l'IA."""
    toks = [_fold(t) for t in name.split()]
    errors, authors, theses = {}, [], []
    try:
        r = _http_json(f"{OPENALEX_URL}/authors", {"search": name, "per-page": 8,
                       "select": "id,display_name,works_count,cited_by_count,last_known_institutions,topics"}).json()
        for a in r.get("results", []):
            dn = _fold(a.get("display_name", ""))
            if all(t in dn for t in toks):
                authors.append(a)
    except Exception as e:
        errors["OpenAlex"] = str(e)[:100] or e.__class__.__name__
    authors = sorted(authors, key=lambda a: -(a.get("works_count") or 0))[:3]
    details = {}
    for a in authors:
        aid = str(a.get("id", "")).rsplit("/", 1)[-1]
        try:
            w = _http_json(f"{OPENALEX_URL}/works", {"filter": "authorships.author.id:" + aid, "sort": "cited_by_count:desc", "per-page": 4, "select": OA_SELECT}).json()
            details[aid] = [_oa_work(x) for x in w.get("results", [])]
        except Exception as e:
            errors["OpenAlex (travaux)"] = str(e)[:100]
    try:
        hal = _search_hal({"query": "", "author": name, "institution": "", "doc_type": "these", "year_from": 0, "year_to": 0, "sort": "relevance", "limit": 5})
        theses = [pp for pp in hal if all(t in _fold(" ".join(pp["authors"])) for t in toks)]
    except Exception as e:
        errors["HAL"] = str(e)[:100] or e.__class__.__name__
    if not authors and not theses:
        if len(errors) >= 2:
            return "Je n'ai pas pu joindre les bases scientifiques (" + "; ".join(f"{k} : {v}" for k, v in errors.items()) + "). Vérifiez la connexion internet puis réessayez."
        return (f"Je n'ai trouvé aucun chercheur nommé « {name} » dans OpenAlex ni dans HAL (thèses). Je ne peux donc pas confirmer qu'il a publié ou fait des thèses, "
                "et je n'invente aucune information. Vérifiez l'orthographe du nom, ou cherchez par sujet dans l'onglet « Articles scientifiques ».")
    out = [f"Voici ce que j'ai trouvé dans les bases scientifiques pour « {name} » (aucune information n'est inventée) :"]
    srcs = []
    for a in authors:
        aid = str(a.get("id", "")).rsplit("/", 1)[-1]
        inst = ", ".join(i.get("display_name", "") for i in (a.get("last_known_institutions") or [])[:2] if i.get("display_name")) or "institution non précisée"
        topics = ", ".join(t.get("display_name", "") for t in (a.get("topics") or [])[:4] if t.get("display_name"))
        out.append(f"\n**{a.get('display_name')}** — {inst}\n{a.get('works_count', '?')} travaux référencés, {a.get('cited_by_count', '?')} citations" + (f" · thèmes : {topics}" if topics else ""))
        for pp in details.get(aid, []):
            out.append(f"- {pp['title'][:120]} ({pp['year'] or 's.d.'}{', ' + pp['venue'] if pp['venue'] else ''}{', thèse' if pp['kind'] else ''})")
        srcs.append(f"OpenAlex : https://openalex.org/{aid}")
    if theses:
        out.append("\n**Thèses trouvées (HAL) :**")
        for pp in theses[:4]:
            out.append(f"- {pp['title'][:120]} ({pp['year'] or 's.d.'}) — {', '.join(pp['authors'][:2])}")
            if pp["url"]:
                srcs.append("HAL : " + pp["url"])
    elif authors:
        out.append("\nAucune thèse écrite par cette personne n'a été trouvée dans HAL (elle peut en avoir encadré, ou sa thèse n'est pas déposée en ligne).")
    if len(authors) > 1:
        out.append("\nPlusieurs chercheurs portent ce nom : vérifiez l'institution pour savoir lequel vous intéresse.")
    out.append("\n**Sources :**\n" + "\n".join("- " + x for x in srcs))
    for k, v in errors.items():
        out.append(f"({k} indisponible : {v})")
    return "\n".join(out)


_RESEARCH_RE = re.compile(r"\b(article|articles|publication|publications|etude|etudes|litterature|travaux sur|recherche sur|recherches sur|etat de l'art|state of the art|revue de|auteurs?|chercheurs?|deja (ete )?(etudie|traite))")


def web_context(question: str) -> tuple[str, list]:
    """Quelques articles trouvés en ligne pour ancrer la réponse (OpenAlex, HAL, Semantic Scholar)."""
    kws = _lead_keywords(question, 6)
    if not kws:
        return "", []
    res = search_papers({"query": " ".join(kws), "limit": 6, "sources": ["openalex", "hal", "semantic"]})
    docs = [d for d in res.get("papers", []) if len({w for w in kws} & set(_thesis_terms(d["title"] + " " + d["abstract"]))) >= min(2, len(kws))][:5]
    if not docs:
        return "", []
    txt = "\n".join(f"[{i}] ({d['source']}, {d['year'] or 's.d.'}) {d['title'][:160]} — {(d['abstract'] or 'résumé non disponible')[:420]}" for i, d in enumerate(docs, 1))
    refs = [f"[{i}] {d['title'][:110]} ({d['year'] or 's.d.'}) — site : {d['source']}" + (f" — {d['url']}" if d.get("url") else "") for i, d in enumerate(docs, 1)]
    return txt, refs


def _wants_thesis_check(text: str) -> bool:
    f = _fold(text)
    ask = bool(re.search(r"\b(piste|existe|deja (traite|etudie|trouve)|a deja ete|similaire|comme celle|trouve dans|travaux)", f))
    if "emines" in f:
        return ask or "these" in f
    return ("these" in f or "memoire" in f) and ask and bool(re.search(r"\b(mines?|ecole)\b", f))


def format_thesis_reply(res: dict) -> str:
    out = res["verdict"].strip()
    if res.get("docs") and "**Sources (" not in out:
        out += "\n\n**Travaux EMINES / UM6P les plus proches :**\n" + "\n".join(
            f"- {d['title'][:110]} ({d['kind'] or 'article'}, {d['year'] or 's.d.'}, {d['source']})" + (f" — {d['url']}" if d.get("url") else "") for d in res["docs"][:5])
    if res.get("hits") and "**Sources (" not in out:
        out += "\n\n**Thèses locales proches :**\n" + "\n".join(f"- {h['title'][:110]} — fichier : {h['name']}" for h in res["hits"][:3])
    if res.get("errors"):
        out += "\n\n(Sources indisponibles : " + ", ".join(res["errors"]) + ".)"
    return out

class _Handler(BaseHTTPRequestHandler):
    server_version = "U-Research"

    def log_message(self, *args):
        pass

    # outils
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict, cookie: str | None = None):
        extra = {"Set-Cookie": cookie} if cookie else None
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", extra)

    def _hosts(self) -> set[str]:
        port = self.server.server_port
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _safe_origin(self) -> bool:
        if self.headers.get("Host", "") not in self._hosts():
            return False
        origin = self.headers.get("Origin")
        return not origin or origin in {f"http://{h}" for h in self._hosts()}

    def _asset(self, name: str):
        import base64
        info = ASSETS.get(name)
        if not info:
            return self._json(404, {"error": "Ressource introuvable."})
        data = base64.b64decode(info[1])
        rng = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "") or "")
        if rng and (rng.group(1) or rng.group(2)):  # la vidéo demande parfois seulement un morceau
            start = int(rng.group(1)) if rng.group(1) else max(len(data) - int(rng.group(2)), 0)
            end = min(int(rng.group(2)), len(data) - 1) if rng.group(1) and rng.group(2) else len(data) - 1
            if start > end:
                return self._send(416, b"", info[0], {"Content-Range": f"bytes */{len(data)}"})
            return self._send(206, data[start:end + 1], info[0],
                              {"Content-Range": f"bytes {start}-{end}/{len(data)}", "Accept-Ranges": "bytes"})
        self._send(200, data, info[0], {"Accept-Ranges": "bytes", "Cache-Control": "max-age=3600"})

    def _user(self) -> str | None:
        for part in self.headers.get("Cookie", "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == "ur_session":
                return SESSIONS.get(value)
        return None

    def _body_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1_000_000:
            return {}
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return {}

    def _login_cookie(self, email: str) -> str:
        token = secrets.token_urlsafe(32)
        SESSIONS[token] = email
        return f"ur_session={token}; HttpOnly; SameSite=Strict; Path=/"

    # GET
    def do_GET(self):
        if not self._safe_origin():
            return self._json(403, {"error": "Accès refusé."})
        path = urlparse(self.path).path
        if path == "/":
            return self._send(200, PAGE_HTML.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if path.startswith("/assets/"):
            return self._asset(path[len("/assets/"):])
        if path == "/api/me":
            email = self._user()
            key = _current_key()
            return self._json(200, {"logged": bool(email), "email": email or "", "engine": get_engine(), "model": local_size(),
                                    "name": _display_name(email or ""),
                                    "key": describe_key(key) if (email and key) else ""})
        if path == "/api/engine":
            if not self._user():
                return self._json(401, {"error": "Connexion requise."})
            with LOCAL_LOCK:
                return self._json(200, dict(LOCAL, engine=get_engine(), model=local_size(), label=local_label(), perf=dict(PERF)))
        if path == "/api/status":
            if not self._user():
                return self._json(401, {"error": "Connexion requise."})
            with JOB_LOCK:
                data = dict(JOB, log=JOB["log"][-60:])
            return self._json(200, data)
        if path == "/api/library":
            if not self._user():
                return self._json(401, {"error": "Connexion requise."})
            return self._library()
        if path == "/api/library/file":   # rouvrir un document déjà envoyé à l'agent (reste dans la Bibliothèque)
            if not self._user():
                return self._json(401, {"error": "Connexion requise."})
            name = os.path.basename(unquote(urlparse(self.path).query.partition("name=")[2]))
            p = os.path.join(LIB_DIR, name)
            if not name or not os.path.isfile(p) or not name.lower().endswith(".pdf"):
                return self._json(404, {"error": "Document introuvable : il a peut-être été supprimé de la Bibliothèque."})
            with open(p, "rb") as f:
                body = f.read()
            return self._send(200, body, "application/pdf", {"Content-Disposition": "inline; filename*=UTF-8''" + quote(name)})
        if path == "/api/library/result":
            if not self._user():
                return self._json(401, {"error": "Connexion requise."})
            return self._library_result(urlparse(self.path).query.partition("name=")[2])
        if path == "/api/sources":
            if not self._user():
                return self._json(401, {"error": "Connexion requise."})
            return self._json(200, src_status())
        if path == "/api/theses":
            if not self._user():
                return self._json(401, {"error": "Connexion requise."})
            return self._json(200, thesis_status())
        if path == "/api/veille":
            email = self._user()
            if not email:
                return self._json(401, {"error": "Connexion requise."})
            return self._json(200, {"topics": veille_list(email)})
        if path == "/api/convs":
            email = self._user()
            if not email:
                return self._json(401, {"error": "Connexion requise."})
            convs = _load_history().get(email, [])
            return self._json(200, {"convs": sorted(convs, key=lambda c: c.get("updated", 0), reverse=True)})
        self._json(404, {"error": "Page introuvable."})

    # POST
    def do_POST(self):
        if not self._safe_origin():
            return self._json(403, {"error": "Accès refusé."})
        path = urlparse(self.path).path
        if path == "/api/login":
            return self._login()
        if path == "/api/register":
            return self._register()
        if path == "/api/logout":
            for part in self.headers.get("Cookie", "").split(";"):
                name, _, value = part.strip().partition("=")
                if name == "ur_session":
                    SESSIONS.pop(value, None)
            return self._json(200, {"ok": True}, "ur_session=; Max-Age=0; Path=/")
        if not self._user():
            return self._json(401, {"error": "Connexion requise."})
        if path == "/api/cancel":
            data = self._body_json()
            conv_id = re.sub(r"[^\w\-]", "", str(data.get("conv", "")))[:60]
            CANCEL.set("chat:" + conv_id if data.get("scope") == "chat" and conv_id else "job")
            return self._json(200, {"ok": True})
        if path == "/api/engine":
            return self._set_engine()
        if path == "/api/upload":
            return self._upload()
        if path == "/api/run":
            return self._run()
        if path == "/api/chat":
            return self._chat()
        if path == "/api/conv/save":
            return self._conv_save()
        if path == "/api/conv/title":
            data = self._body_json()
            msgs = [{"role": "assistant" if m.get("role") == "assistant" else "user", "content": str(m.get("content", ""))[:1500],
                     "files": [str(f)[:80] for f in (m.get("files") or [])[:3]] if isinstance(m.get("files"), list) else []}
                    for m in (data.get("messages") if isinstance(data.get("messages"), list) else [])[-10:] if isinstance(m, dict)]
            if not msgs:
                return self._json(400, {"error": "Discussion vide."})
            busy = JOB.get("state") == "running"
            return self._json(200, {"title": _fallback_title(msgs) if busy else make_title(msgs)})
        if path == "/api/conv/delete":
            return self._conv_delete()
        if path == "/api/library/delete":
            return self._library_delete()
        if path.startswith(("/api/theses/", "/api/papers/", "/api/veille/", "/api/sources", "/api/indicators")):
            return self._science(path)
        self._json(404, {"error": "Page introuvable."})

    def _login(self):
        data = self._body_json()
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))
        if not EMAIL_RE.fullmatch(email):
            return self._json(400, {"error": "Utilisez votre adresse e-mail UM6P (votre.nom@um6p.ma)."})
        accounts = _load_accounts()
        if email not in accounts:
            return self._json(200, {"status": "new"})
        count, first = _fails.get(email, [0, time.time()])
        if time.time() - first > 60:
            count, first = 0, time.time()
        if count >= 5:
            return self._json(429, {"error": "Trop de tentatives : attendez une minute avant de réessayer."})
        acc = accounts[email]
        if _password_ok(password, acc["salt"], acc["hash"]):
            _fails.pop(email, None)
            return self._json(200, {"status": "ok"}, self._login_cookie(email))
        _fails[email] = [count + 1, first]
        self._json(401, {"error": "E-mail ou mot de passe incorrect."})

    def _register(self):
        data = self._body_json()
        email = str(data.get("email", "")).strip().lower()
        password = str(data.get("password", ""))
        if not EMAIL_RE.fullmatch(email):
            return self._json(400, {"error": "Utilisez votre adresse e-mail UM6P (votre.nom@um6p.ma)."})
        if len(password) < 8:
            return self._json(400, {"error": "Le mot de passe doit contenir au moins 8 caractères."})
        if password != str(data.get("confirm", "")):
            return self._json(400, {"error": "Les deux mots de passe ne sont pas identiques."})
        accounts = _load_accounts()
        if email in accounts:
            return self._json(400, {"error": "Ce compte existe déjà : connectez-vous."})
        salt, digest = _hash_password(password)
        accounts[email] = {"salt": salt, "hash": digest}
        _save_accounts(accounts)
        self._json(200, {"ok": True}, self._login_cookie(email))

    def _set_engine(self):
        set_engine("local")
        with LOCAL_LOCK:
            if LOCAL["state"] != "working":
                LOCAL.update(state="working", message="Préparation de " + local_label() + "...", pct=0)
                threading.Thread(target=_prepare_local, daemon=True).start()
        self._json(200, {"ok": True, "engine": "local", "model": local_size(), "key": describe_key(LOCAL_KEY)})

    def _upload(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_UPLOAD:
            return self._json(400, {"error": "Fichier vide ou trop gros (100 Mo maximum)."})
        raw = self.rfile.read(length)
        name = os.path.basename(unquote(self.headers.get("X-Filename", "document.pdf")))
        name = re.sub(r"[^\w.\- ()]", "_", name) or "document.pdf"
        low = name.lower()
        if low.endswith(DATA_EXT):
            if low.endswith(".xlsx") and not raw.startswith(b"PK"):
                return self._json(400, {"error": "Ce fichier n'est pas un classeur Excel valide."})
            if low.endswith(".xls") and not raw.startswith(b"\xd0\xcf\x11\xe0"):
                return self._json(400, {"error": "Ce fichier n'est pas un classeur Excel valide."})
        else:
            if not low.endswith(".pdf"):
                name += ".pdf"
            if not raw.startswith(b"%PDF"):
                return self._json(400, {"error": "Formats acceptés : PDF (thèses, articles), CSV ou Excel (données)."})
        info = _file_info(_save_to_library(name, raw))
        self._json(200, info)

    def _library(self):
        docs = []
        if os.path.isdir(LIB_DIR):
            for f in os.listdir(LIB_DIR):
                p = os.path.join(LIB_DIR, f)
                if os.path.isfile(p) and (f.lower().endswith(".pdf") or f.lower().endswith(DATA_EXT)):
                    docs.append(_file_info(p))
        results = []
        if os.path.isdir(RESULTS_DIR):
            for f in os.listdir(RESULTS_DIR):
                p = os.path.join(RESULTS_DIR, f)
                if os.path.isfile(p) and f.lower().endswith(".txt"):
                    st = os.stat(p)
                    results.append({"name": f, "size": st.st_size, "date": st.st_mtime})
        self._json(200, {"docs": sorted(docs, key=lambda d: -d["date"]), "results": sorted(results, key=lambda d: -d["date"])})

    def _library_result(self, name: str):
        name = os.path.basename(unquote(name))
        p = os.path.join(RESULTS_DIR, name)
        if not os.path.isfile(p):
            return self._json(404, {"error": "Résultat introuvable."})
        with open(p, encoding="utf-8", errors="replace") as f:
            self._json(200, {"name": name, "content": f.read()})

    def _library_delete(self):
        data = self._body_json()
        if data.get("kind") == "result":
            p = os.path.join(RESULTS_DIR, os.path.basename(str(data.get("name", ""))))
        else:
            p = UPLOADS.get(str(data.get("id", "")), "")
            if not p or os.path.dirname(os.path.abspath(p)) != os.path.abspath(LIB_DIR):
                return self._json(404, {"error": "Document introuvable."})
        try:
            os.remove(p)
        except OSError:
            return self._json(404, {"error": "Fichier introuvable."})
        for fid in [k for k, v in UPLOADS.items() if v == p]:
            UPLOADS.pop(fid, None)
            CHAT_CHUNKS.pop(fid, None)
            DATA_CACHE.pop(fid, None)
        self._json(200, {"ok": True})

    def _conv_save(self):
        data = self._body_json()
        cid = str(data.get("id", ""))
        msgs = data.get("messages")
        if not re.fullmatch(r"[A-Za-z0-9-]{6,40}", cid) or not isinstance(msgs, list):
            return self._json(400, {"error": "Conversation invalide."})
        clean = []
        for m in msgs[-200:]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                item = {"role": m["role"], "content": m["content"][:120000]}
                if isinstance(m.get("files"), list):
                    item["files"] = [str(f)[:120] for f in m["files"][:MAX_THESES]]
                if isinstance(m.get("filename"), str):
                    item["filename"] = m["filename"][:150]
                if m.get("err") is True:
                    item["err"] = True
                clean.append(item)
        email = self._user()
        with HISTORY_LOCK:
            hist = _load_history()
            convs = [c for c in hist.get(email, []) if c.get("id") != cid]
            mode = data.get("mode") if data.get("mode") in MODE_PROMPTS else None
            convs.append({"id": cid, "title": str(data.get("title", "Conversation"))[:80] or "Conversation",
                          "mode": mode, "messages": clean, "updated": time.time()})
            hist[email] = sorted(convs, key=lambda c: c["updated"], reverse=True)[:100]
            _save_history(hist)
        self._json(200, {"ok": True})

    def _conv_delete(self):
        cid = str(self._body_json().get("id", ""))
        email = self._user()
        with HISTORY_LOCK:
            hist = _load_history()
            hist[email] = [c for c in hist.get(email, []) if c.get("id") != cid]
            _save_history(hist)
        self._json(200, {"ok": True})

    def _science(self, path):
        email = self._user()
        try:
            if path == "/api/theses/upload":
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0 or length > MAX_UPLOAD:
                    return self._json(400, {"error": "Fichier vide ou trop gros (100 Mo maximum)."})
                raw = self.rfile.read(length)
                if not raw.startswith(b"%PDF"):
                    return self._json(400, {"error": "Seuls les PDF de thèses sont acceptés ici."})
                name = os.path.basename(unquote(self.headers.get("X-Filename", "these.pdf")))
                name = re.sub(r"[^\w.\- ()]", "_", name) or "these.pdf"
                if not name.lower().endswith(".pdf"):
                    name += ".pdf"
                saved = thesis_save_pdf(name, raw)
                thesis_reindex()
                return self._json(200, {"name": saved})
            data = self._body_json()
            if path == "/api/theses/reindex":
                thesis_reindex()
                return self._json(200, {"ok": True})
            if path == "/api/theses/delete":
                thesis_delete(str(data.get("name", "")))
                return self._json(200, {"ok": True})
            if path == "/api/theses/search":
                return self._json(200, {"hits": thesis_search(str(data.get("query", ""))[:1500])})
            if path == "/api/theses/check":
                return self._json(200, thesis_check(data.get("query"), _lead_text_from_files([data.get("file")] if data.get("file") else [])))
            if path == "/api/sources":
                return self._json(200, src_status())
            if path == "/api/sources/keys":
                src_keys_save(str(data.get("name", "")), str(data.get("key", "")))
                return self._json(200, src_status())
            if path == "/api/indicators":
                parts, out = [], {}
                if str(data.get("author", "")).strip():
                    nm = str(data["author"]).strip()[:120]
                    out["author"] = author_indicators(nm, str(data.get("hint", ""))[:150])
                    parts.append(format_author_indicators(out["author"], nm))
                out["text"] = "\n\n---\n\n".join(parts) or "Indiquez un auteur ou une revue."
                return self._json(200, out)
            if path == "/api/papers/search":
                return self._json(200, search_papers(data))
            if path == "/api/papers/similar":
                return self._json(200, similar_papers(data))
            if path == "/api/papers/synthesis":
                if not _current_key():
                    return self._json(400, {"error": "Le moteur d'IA n'est pas configuré (voir Moteur d'IA et clé API).", "needs_key": True})
                return self._json(200, {"text": papers_synthesis(str(data.get("topic", "")), data.get("papers") if isinstance(data.get("papers"), list) else [])})
            if path == "/api/veille/add":
                return self._json(200, {"topic": veille_add(email, data)})
            if path == "/api/veille/delete":
                veille_delete(email, str(data.get("id", "")))
                return self._json(200, {"ok": True})
            if path == "/api/veille/check":
                return self._json(200, veille_check(email, str(data.get("id", ""))))
        except ValueError as e:
            return self._json(400, {"error": str(e)})
        except (Exception, SystemExit) as e:
            return self._json(500, {"error": str(e) or e.__class__.__name__})
        self._json(404, {"error": "Page introuvable."})

    def _chat(self):
        data = self._body_json()
        CANCEL.use("chat:" + re.sub(r"[^\w\-]", "", str(data.get("conv", "")))[:60])   # arrêt propre à cette discussion
        raw = data.get("messages")
        if not isinstance(raw, list):
            return self._json(400, {"error": "Message invalide."})
        history = []
        for m in raw:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                history.append({"role": m["role"], "content": m["content"][:3500]})
        if not history or history[-1]["role"] != "user" or not history[-1]["content"].strip():
            return self._json(400, {"error": "Écrivez une question."})
        kept, total = [], 0  # limite d'historique (garde les demandes courtes)
        for m in reversed(history):
            total += len(m["content"])
            if kept and total > (4500 if get_engine() == "local" else 9000):
                break
            kept.append(m)
        history = kept[::-1]
        while history and history[0]["role"] != "user":
            history.pop(0)
        _last = history[-1]["content"]
        if not (data.get("files") or data.get("file")):
            _iq = indicator_query(_last)
            if _iq:
                try:
                    return self._json(200, {"reply": indicators_reply(*_iq)})
                except (Exception, SystemExit) as e:
                    return self._json(500, {"error": str(e) or e.__class__.__name__})
            _nm = _author_query(_last)
            if _nm:
                try:
                    return self._json(200, {"reply": author_lookup(_nm)})
                except (Exception, SystemExit) as e:
                    return self._json(500, {"error": str(e) or e.__class__.__name__})
        if not _current_key():
            return self._json(400, {"error": "Le moteur d'IA (Llama 3.2 3B sur le PC) n'est pas prêt.", "needs_key": True})
        if _wants_thesis_check(history[-1]["content"]) and (not (data.get("files") or data.get("file")) or "emines" in _fold(history[-1]["content"])):
            try:
                fids = data.get("files") or ([data["file"]] if data.get("file") else [])
                return self._json(200, {"reply": format_thesis_reply(thesis_check(history[-1]["content"], _lead_text_from_files(fids)))})
            except (Exception, SystemExit) as e:
                return self._json(500, {"error": str(e) or e.__class__.__name__})
        ids = data.get("files") or ([data["file"]] if data.get("file") else [])
        chunks, names, data_blocks = [], [], []
        for file_id in ids[:MAX_THESES]:
            if file_id not in UPLOADS or not os.path.isfile(UPLOADS[file_id]):
                return self._json(400, {"error": "Un document joint n'est plus disponible : joignez-le à nouveau."})
            name = os.path.basename(UPLOADS[file_id])
            try:
                if name.lower().endswith(DATA_EXT):
                    if file_id not in DATA_CACHE:
                        DATA_CACHE[file_id] = summarize_data_file(UPLOADS[file_id], 3500 if get_engine() == "local" else 5500)
                    data_blocks.append(f"[{name}]\n" + DATA_CACHE[file_id])
                else:
                    if file_id not in CHAT_CHUNKS:
                        CHAT_CHUNKS[file_id] = split_text(extract_text_from_pdf(UPLOADS[file_id]), 1500)
                    chunks += [f"[{name}] " + c for c in CHAT_CHUNKS[file_id]]
            except (Exception, SystemExit) as e:
                return self._json(400, {"error": f"« {name} » : " + (str(e) or "lecture du fichier impossible.")})
            names.append(name)
        web_text, web_refs = "", []
        if not ids and data.get("mode") in (None, "", "idees") and _RESEARCH_RE.search(_fold(_last)):
            try:
                web_text, web_refs = web_context(_last)
            except (Exception, SystemExit):
                web_text, web_refs = "", []
        try:
            _reply = chat_answer(history, chunks or None, names, data.get("mode"), "\n\n".join(data_blocks), web_text)
            if web_refs:
                _reply += "\n\n**Sources (sites où ces informations ont été trouvées) :**\n" + "\n".join(web_refs)
            self._json(200, {"reply": _reply})
        except (Exception, SystemExit) as e:
            self._json(500, {"error": str(e) or e.__class__.__name__})

    def _run(self):
        data = self._body_json()
        task_name = data.get("task")
        ids = data.get("files") or []
        if task_name not in TASKS or not isinstance(ids, list):
            return self._json(400, {"error": "Choix invalide."})
        paths = [UPLOADS[i] for i in ids if i in UPLOADS]
        if any(not p.lower().endswith(".pdf") for p in paths):
            return self._json(400, {"error": "Cette fonction lit des PDF. Pour un fichier CSV ou Excel, posez votre question dans le chat (« Analyser des données »)."})
        if task_name == "comparaison":
            if not 2 <= len(paths) <= MAX_THESES:
                return self._json(400, {"error": f"Choisissez entre 2 et {MAX_THESES} thèses."})
        elif not 1 <= len(paths) <= MAX_THESES:
            return self._json(400, {"error": f"Joignez entre 1 et {MAX_THESES} documents."})
        if not _current_key():
            return self._json(400, {"error": "Le moteur d'IA (Llama 3.2 3B sur le PC) n'est pas prêt.", "needs_key": True})
        with JOB_LOCK:
            if JOB["state"] == "running":
                return self._json(409, {"error": "Un traitement est déjà en cours."})
            JOB.update(state="running", log=[], result="", title="", filename="", saved="", error="")
        threading.Thread(target=_run_job, args=(task_name, paths, bool(data.get("full"))), daemon=True).start()
        self._json(200, {"ok": True})


def run_web_interface(port: int = 8765):
    os.makedirs(LIB_DIR, exist_ok=True)
    os.makedirs(THESES_DIR, exist_ok=True)
    _thesis_load()
    thesis_reindex()  # lit les thèses déposées dans le dossier Theses_EMINES (seulement les nouvelles)
    server = None
    for p in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), _Handler)  # accessible depuis cet ordinateur seulement
            break
        except OSError:
            continue
    if server is None:
        sys.exit("Impossible de démarrer l'interface (ports occupés). Fermez les autres fenêtres du programme.")
    url = f"http://localhost:{server.server_port}"
    print("=" * 60)
    print("U-Research : l'interface est ouverte dans votre navigateur.")
    print(f"Si elle ne s'ouvre pas toute seule, copiez cette adresse dans Chrome : {url}")
    print("Pour arrêter le programme : fermez cette fenêtre (ou cliquez sur Stop dans Spyder).")
    print("=" * 60)
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

PAGE_HTML = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>U-Research | Assistant de recherche scientifique</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent}
html,body{width:100%;height:100%;font-family:'Inter',system-ui,-apple-system,'Segoe UI',Arial,sans-serif;background:#fff;color:#0f172a;overflow-x:hidden}
.hidden{display:none!important}
button{font-family:inherit}
/* ---------- vidéo d'introduction ---------- */
.intro-overlay{position:fixed;inset:0;width:100vw;height:100vh;background:#fff;z-index:9999;display:flex;align-items:center;justify-content:center;overflow:hidden;transition:opacity .6s ease,visibility .6s ease}
.intro-overlay.gone{opacity:0;visibility:hidden;pointer-events:none}
.intro-overlay video{width:100vw;height:100vh;object-fit:cover;transform:scale(1.18);transform-origin:center;background:#fff}
.skip-intro-btn{position:fixed;bottom:28px;right:32px;padding:10px 20px;background:rgba(11,37,69,.08);color:#0b2545;border:1px solid rgba(11,37,69,.2);border-radius:50px;font-size:13.5px;font-weight:600;cursor:pointer;z-index:10000;transition:all .2s}
.skip-intro-btn:hover{background:#f25c05;color:#fff;border-color:#f25c05}
/* ---------- connexion ---------- */
.login-card{width:100vw;min-height:100vh;background:#fff;display:flex;position:relative;overflow:hidden}
.left-panel{flex:1.38;min-height:100vh;position:relative;background:linear-gradient(180deg,rgba(165,195,225,.72) 0%,rgba(45,95,145,.35) 45%,rgba(15,35,60,.38) 100%),url('/assets/pergola.jpg') center bottom/cover no-repeat;display:flex;flex-direction:column;justify-content:space-between;padding:36px 44px;color:#fff}
.left-panel::after{content:"";position:absolute;bottom:0;left:0;width:260px;height:120px;background:#f25c05;clip-path:polygon(0 0,0 100%,100% 100%);z-index:2;pointer-events:none}
.top-logos{display:flex;align-items:center;gap:24px;z-index:3}
.logo-emines-img{height:84px;width:auto;object-fit:contain;mix-blend-mode:multiply}
.logo-divider{width:2.5px;height:88px;background:#16325c}
.logo-um6p-img{height:102px;width:auto;object-fit:contain;mix-blend-mode:multiply}
.brand-center{text-align:center;margin:auto 0;padding-bottom:40px;z-index:3;display:flex;flex-direction:column;align-items:center}
.einstein-logo-img{width:150px;height:150px;margin-bottom:12px;filter:drop-shadow(0 12px 28px rgba(5,25,55,.45))}
.einstein-logo-img.ready{opacity:1}
.brand-title{font-size:46px;font-weight:800;letter-spacing:-.5px;text-shadow:0 2px 10px rgba(0,0,0,.45)}
.brand-title .orange-u{color:#ff6b00}
.brand-subtitle{font-size:16px;font-weight:500;margin-top:6px;line-height:1.4;color:#fff;text-shadow:0 1px 8px rgba(0,0,0,.6)}
.right-panel{flex:1;min-height:100vh;background:#f8fafc;padding:56px;display:flex;flex-direction:column;justify-content:center;position:relative;z-index:4;border-top-left-radius:36px;border-bottom-left-radius:36px;margin-left:-28px;box-shadow:-12px 0 32px rgba(0,0,0,.08)}
.welcome-header h1{font-size:30px;font-weight:800;color:#0b2545;line-height:1.2}
.welcome-header .highlight{color:#f25c05;display:block;font-size:34px}
.welcome-header p{color:#475569;font-size:14.5px;margin:10px 0 24px;line-height:1.45}
.input-group{position:relative;margin-bottom:16px}
.input-group input{width:100%;padding:15px 46px 15px 48px;border:1.5px solid #e2e8f0;border-radius:50px;font-size:14px;font-family:inherit;color:#1e293b;background:#fff;outline:none;transition:all .25s}
.input-group input:focus{border-color:#f25c05;box-shadow:0 0 0 4px rgba(242,92,5,.12)}
.input-icon{position:absolute;left:18px;top:50%;transform:translateY(-50%);color:#475569;display:flex;align-items:center;pointer-events:none}
.toggle-password{position:absolute;right:14px;top:50%;transform:translateY(-50%);background:none;border:none;color:#64748b;cursor:pointer;display:flex;align-items:center;justify-content:center;width:34px;height:34px;border-radius:50%}
.toggle-password:hover{color:#0b2545;background:#f1f5f9}
.btn-primary{width:100%;padding:15px;margin-top:8px;background:linear-gradient(90deg,#f25c05,#ff7b00);color:#fff;border:none;border-radius:50px;font-size:15px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:10px;box-shadow:0 8px 20px rgba(242,92,5,.32);transition:transform .15s,box-shadow .2s}
.btn-primary:hover{transform:translateY(-2px);box-shadow:0 12px 24px rgba(242,92,5,.42)}
.btn-primary:active{transform:scale(.97)}
.separator{display:flex;align-items:center;text-align:center;color:#94a3b8;font-size:13px;margin:16px 0 8px}
.separator::before,.separator::after{content:"";flex:1;border-bottom:1px solid #e2e8f0}
.separator span{padding:0 12px}
.forgot-link{display:block;text-align:center;color:#0056d2;font-size:13.5px;font-weight:600;text-decoration:underline;margin-bottom:14px;padding:6px 10px;cursor:pointer}
.forgot-link:hover{color:#f25c05}
.btn-secondary{width:100%;padding:14px;background:#fff;color:#0b2545;border:1.5px solid #1e3a5f;border-radius:50px;font-size:14.5px;font-weight:700;cursor:pointer;display:flex;align-items:center;justify-content:center;gap:10px;transition:all .2s}
.btn-secondary:hover{background:#0b2545;color:#fff}
.loginmsg{min-height:20px;margin:2px 4px 6px;font-size:13px;color:#b3261e;line-height:1.4}
.loginmsg.info{color:#0b2545}
.toast-message{position:fixed;bottom:24px;right:24px;max-width:min(420px,90vw);background:#0b2545;color:#fff;padding:14px 22px;border-radius:12px;font-size:14px;font-weight:500;box-shadow:0 10px 25px rgba(0,0,0,.25);border-left:4px solid #f25c05;opacity:0;transform:translateY(20px);pointer-events:none;transition:all .3s;z-index:20000;line-height:1.4}
.toast-message.show{opacity:1;transform:translateY(0)}
/* ---------- application ---------- */
.app-layout{display:flex;width:100vw;height:100vh;background:#fff;overflow:hidden}
.sidebar{width:265px;min-width:265px;background:#092c52;color:#fff;display:flex;flex-direction:column;padding:22px 16px 16px;position:relative;z-index:30;height:100vh}
.brand-header{display:flex;flex-direction:column;align-items:center;margin-bottom:18px}
.sidebar-einstein{width:58px;height:58px;margin-bottom:8px;filter:drop-shadow(0 6px 14px rgba(0,0,0,.35))}
.sidebar-einstein.ready{opacity:1}
.sidebar-brand-title{font-size:22px;font-weight:800;letter-spacing:-.3px}
.sidebar-brand-title .orange-u{color:#ff6b00}
.new-chat-btn{width:100%;padding:12px 16px;background:#f25c05;color:#fff;border:none;border-radius:12px;font-size:14px;font-weight:700;display:flex;align-items:center;gap:10px;cursor:pointer;box-shadow:0 6px 16px rgba(242,92,5,.3);transition:transform .15s,background .2s;margin-bottom:14px}
.new-chat-btn:hover{background:#ff6b00;transform:translateY(-1px)}
.nav-menu{display:flex;flex-direction:column;gap:4px;margin-bottom:16px}
.nav-item{width:100%;padding:10px 14px;background:transparent;color:#e2e8f0;border:none;border-radius:10px;font-size:14px;font-weight:500;display:flex;align-items:center;gap:12px;cursor:pointer;text-align:left}
.nav-item:hover,.nav-item.active{background:rgba(255,255,255,.1);color:#fff}
.recent-section{flex:1;overflow-y:auto;min-height:0}
.recent-title{font-size:12px;font-weight:600;color:#94a3b8;padding:0 10px 8px}
.hsearch{width:100%;margin:0 0 8px;padding:9px 12px;border-radius:10px;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.08);color:#fff;font-size:13px;outline:none;font-family:inherit}
.hsearch::placeholder{color:#94a3b8}
.recent-list{display:flex;flex-direction:column;gap:3px}
.recent-item{width:100%;padding:9px 10px 9px 12px;background:transparent;color:#cbd5e1;border-radius:10px;font-size:13px;display:flex;align-items:center;gap:10px;cursor:pointer;text-align:left;white-space:nowrap;overflow:hidden;border:none}
.recent-item:hover,.recent-item.on{background:rgba(255,255,255,.1);color:#fff}
.recent-item svg{flex:none}
.recent-item span{overflow:hidden;text-overflow:ellipsis;flex:1}
.recent-item .del{flex:none;opacity:0;background:none;border:none;color:#cbd5e1;font-size:17px;line-height:1;cursor:pointer;padding:0 4px;border-radius:6px}
.recent-item:hover .del{opacity:1}
.recent-item .del:hover{color:#fff;background:rgba(255,255,255,.18)}
.recent-empty{padding:8px 12px;font-size:12.5px;color:#94a3b8}
.user-profile-wrapper{position:relative;padding-top:12px;border-top:1px solid rgba(255,255,255,.12);margin-top:8px}
.user-profile-btn{width:100%;padding:8px 10px;background:transparent;color:#fff;border:none;border-radius:12px;display:flex;align-items:center;justify-content:space-between;cursor:pointer}
.user-profile-btn:hover{background:rgba(255,255,255,.08)}
.user-info{display:flex;align-items:center;gap:10px;min-width:0}
.avatar-badge{width:34px;height:34px;border-radius:50%;background:#f25c05;color:#fff;font-size:13px;font-weight:700;display:flex;align-items:center;justify-content:center;flex:none}
.user-name{font-size:13.5px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.profile-menu{position:absolute;bottom:58px;left:0;right:0;background:#0f3a68;border:1px solid rgba(255,255,255,.15);border-radius:12px;padding:6px;box-shadow:0 10px 25px rgba(0,0,0,.35);display:none;flex-direction:column;gap:2px}
.profile-menu.open{display:flex}
.profile-menu .pmail{padding:8px 12px 6px;font-size:12px;color:#94a3b8;word-break:break-all}
.profile-menu button{width:100%;padding:9px 12px;background:transparent;color:#fff;border:none;border-radius:8px;font-size:13px;text-align:left;cursor:pointer}
.profile-menu button:hover{background:rgba(255,255,255,.12)}
.main-content{flex:1;min-width:0;height:100vh;background:#fff;padding:18px 44px 20px;display:flex;flex-direction:column}
.top-header{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex:none}
.menu-btn{display:none;background:#092c52;color:#fff;border:none;border-radius:10px;width:40px;height:40px;cursor:pointer;align-items:center;justify-content:center}
.header-logos{display:flex;align-items:center;gap:16px;margin-left:auto}
.header-emines-img{height:46px;width:auto;object-fit:contain;mix-blend-mode:multiply}
.header-divider{width:2px;height:42px;background:#16325c}
.header-um6p-img{height:54px;width:auto;object-fit:contain;mix-blend-mode:multiply}
#scroller{flex:1;overflow-y:auto;min-height:0;padding:2px 4px 8px}
.hero-banner{width:100%;height:200px;border-radius:18px;overflow:hidden;box-shadow:0 8px 24px rgba(15,23,42,.08);margin-bottom:22px}
.hero-banner img{width:100%;height:100%;object-fit:cover;display:block}
.hero-text{text-align:center;margin-bottom:20px}
.hero-text h1{font-size:28px;font-weight:800;color:#092c52;margin-bottom:6px}
.hero-text p{font-size:14.5px;color:#475569}
.action-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:12px}
.action-card{background:#fff;border:1.5px solid #e2e8f0;border-radius:16px;padding:20px 14px;display:flex;flex-direction:column;align-items:center;text-align:center;gap:12px;cursor:pointer;transition:all .2s;user-select:none}
.action-card:hover{border-color:#f25c05;box-shadow:0 10px 22px rgba(242,92,5,.1);transform:translateY(-2px)}
.action-card.on{border-color:#f25c05;background:#fff6f0}
.action-card svg{width:34px;height:34px;color:#f25c05}
.action-card span{font-size:13.5px;font-weight:600;color:#1e293b;line-height:1.35}
/* conversation */
.bub{max-width:min(780px,92%);padding:12px 16px;border-radius:16px;margin:0 0 6px;font-size:14.5px;line-height:1.55;white-space:pre-wrap;word-wrap:break-word;overflow-wrap:anywhere}
.bub.bot.md{white-space:normal;max-width:min(980px,97%)}
.md>*:first-child{margin-top:0}.md>*:last-child{margin-bottom:0}
.md p{margin:0 0 9px}.md h3{font-size:17px;color:#092c52;margin:14px 0 8px}.md h4{font-size:14.5px;color:#092c52;margin:14px 0 6px;padding-bottom:3px;border-bottom:2px solid #fde6d6}
.md ul{margin:0 0 10px 0;padding-left:20px}.md li{margin:2px 0}.md hr{border:none;border-top:1px solid #dbe3ee;margin:12px 0}
.md code{background:#e8eef6;border-radius:5px;padding:1px 5px;font-size:.92em}
.md .tbl-wrap{overflow-x:auto;margin:10px 0 14px;border:1px solid #d6dfeb;border-radius:12px;background:#fff}
.md table.mdt{border-collapse:collapse;width:100%;min-width:620px;font-size:13.5px;line-height:1.5}
.md table.mdt thead th{background:#092c52;color:#fff;text-align:left;padding:10px 12px;font-weight:600;vertical-align:top;border-left:1px solid #1b4373}
.md table.mdt thead th:first-child{border-left:none;width:130px}
.md table.mdt td,.md table.mdt th.rh{padding:9px 12px;border-top:1px solid #e3eaf3;vertical-align:top;text-align:left}
.md table.mdt th.rh{background:#f4f7fb;color:#092c52;font-weight:700;border-right:1px solid #e3eaf3}
.md table.mdt tbody tr:nth-child(even) td{background:#fafcff}
.md table.mdt th,.md table.mdt td{overflow-wrap:break-word;word-break:normal}
.md table.mdt thead th{overflow-wrap:normal;hyphens:none}
.ind-row{display:grid;grid-template-columns:1fr 1fr auto;gap:10px;align-items:end;margin-bottom:12px}
.ind-row label{display:flex;flex-direction:column;font-size:12.5px;font-weight:600;color:#475569;gap:4px}
.ind-row input{padding:10px 12px;border:1.5px solid #e2e8f0;border-radius:12px;font-size:14px;font-family:inherit;outline:none}
.ind-row input:focus{border-color:#f25c05}
@media(max-width:700px){.ind-row{grid-template-columns:1fr}}
.bub.user{margin-left:auto;background:#092c52;color:#fff;border-bottom-right-radius:5px}
.bub.bot{background:#f1f5f9;color:#0f172a;border-bottom-left-radius:5px;border-left:3px solid #f25c05}
.bub.err{background:#fdecea;color:#b3261e;border-left-color:#b3261e}
.bub.wait{color:#475569;font-style:italic}
.bub .fl{display:block;font-size:12.5px;opacity:.85;margin-bottom:6px}
.bub .fl a{color:inherit;text-decoration:underline;cursor:pointer}
.acts{display:flex;gap:8px;margin:0 0 16px 4px}
.acts button{background:#fff;border:1px solid #cbd5e1;border-radius:8px;padding:5px 11px;font-size:12.5px;color:#334155;cursor:pointer}
.acts button:hover{border-color:#f25c05;color:#f25c05}
#msgList{display:flex;flex-direction:column;padding-top:6px}
/* zone de saisie */
.composer{flex:none;padding-top:6px}
.modebar,.attached,.quick{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:8px}
.chip{display:flex;align-items:center;gap:8px;background:#fff6f0;border:1px solid #f9c9a8;color:#7c2d05;border-radius:50px;padding:5px 8px 5px 12px;font-size:12.5px;font-weight:600;max-width:100%}
.chip.file{background:#eef4fb;border-color:#c6d9ee;color:#092c52}
.chip span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:260px}
.chip button{background:none;border:none;font-size:16px;line-height:1;color:inherit;cursor:pointer;padding:0 3px;border-radius:50%}
.quick button{background:#fff;border:1.5px solid #092c52;color:#092c52;border-radius:50px;padding:7px 15px;font-size:13px;font-weight:600;cursor:pointer}
.quick button:hover{background:#092c52;color:#fff}
.fullopt{display:flex;align-items:center;gap:7px;font-size:12.5px;color:#475569;margin:0 0 8px 4px;cursor:pointer}
.fullopt input{accent-color:#f25c05}
.hint{min-height:16px;font-size:12.5px;color:#b45309;margin:0 0 6px 8px}
.prompt-bar{width:100%;background:#fff;border:1.5px solid #e2e8f0;border-radius:50px;padding:8px 8px 8px 14px;display:flex;align-items:center;gap:10px;box-shadow:0 6px 20px rgba(15,23,42,.05);transition:border-color .2s,box-shadow .2s}
.prompt-bar:focus-within,.main-content.drag .prompt-bar{border-color:#f25c05;box-shadow:0 8px 24px rgba(242,92,5,.12)}
.attach-btn{width:36px;height:36px;border-radius:50%;border:none;background:transparent;color:#64748b;display:flex;align-items:center;justify-content:center;cursor:pointer;flex:none}
.attach-btn:hover{background:#f1f5f9;color:#092c52}
.prompt-bar input{flex:1;min-width:0;border:none;outline:none;font-size:14.5px;font-family:inherit;color:#0f172a;background:transparent}
.send-btn{width:44px;height:44px;border-radius:50%;border:none;background:#f25c05;color:#fff;display:flex;align-items:center;justify-content:center;cursor:pointer;box-shadow:0 4px 12px rgba(242,92,5,.35);transition:transform .15s,background .2s,opacity .2s;flex:none}
.send-btn:hover{background:#ff6b00;transform:scale(1.04)}
.send-btn.off{opacity:.45;cursor:default}
.sinput{width:100%;padding:12px 16px;border:1.5px solid #e2e8f0;border-radius:50px;font-size:14.5px;outline:none;font-family:inherit;margin-bottom:12px}
.sinput:focus{border-color:#f25c05}
.recent-item .spin{flex:none;font-size:11px;color:#ffb27a}
.foot{font-size:11.5px;color:#94a3b8;text-align:center;margin-top:7px}

/* articles scientifiques / thèses EMINES */
.sci-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-bottom:10px}
.sci-grid label{font-size:11.5px;font-weight:700;color:#475569;display:flex;flex-direction:column;gap:3px}
.sci-grid .span3{grid-column:span 3}.sci-grid .span2{grid-column:span 2}.sci-grid .span4{grid-column:span 4}
.sci-grid input,.sci-grid select,.sci-ta{border:1.5px solid #cbd5e1;border-radius:10px;padding:8px 10px;font-size:13.5px;font-family:inherit;outline:none;background:#fff;color:#0f172a;width:100%}
.sci-grid input:focus,.sci-grid select:focus,.sci-ta:focus{border-color:#f25c05}
.sci-ta{min-height:92px;resize:vertical;margin-bottom:10px}
.srcs{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;color:#334155;margin-bottom:10px}
.srcs label{display:flex;align-items:center;gap:5px;font-weight:600}
.sci-act{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}
.paper{border:1px solid #e2e8f0;border-radius:14px;padding:12px 14px;margin-bottom:10px;background:#fff}
.paper h4{font-size:14.5px;color:#092c52;margin-bottom:4px;line-height:1.35}
.paper h4 a{color:inherit;text-decoration:none}.paper h4 a:hover{color:#f25c05;text-decoration:underline}
.paper .meta{font-size:12.5px;color:#64748b;margin-bottom:6px}
.paper .abs{font-size:13px;color:#334155;line-height:1.5;margin-bottom:8px;cursor:pointer}
.badge{display:inline-block;background:#fff3e8;color:#c2410c;border-radius:50px;padding:2px 9px;font-size:11.5px;font-weight:700;margin-right:6px}
.badge.b{background:#e8f1fb;color:#092c52}
.pbtn{display:flex;gap:6px;flex-wrap:wrap}
.pbtn button,.pbtn a{border:1px solid #cbd5e1;background:#fff;border-radius:8px;padding:5px 10px;font-size:12px;cursor:pointer;color:#334155;text-decoration:none}
.pbtn button:hover,.pbtn a:hover{border-color:#f25c05;color:#f25c05}
.sci-note{font-size:12.5px;color:#92400e;background:#fffbeb;border:1px solid #fde68a;border-radius:10px;padding:8px 11px;margin-bottom:8px}
.sci-box{background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:14px;font-size:14px;line-height:1.6;color:#0f172a;margin-bottom:12px;white-space:pre-wrap}
.sci-prog{height:8px;background:#e2e8f0;border-radius:6px;overflow:hidden;margin:6px 0 10px}.sci-prog i{display:block;height:100%;background:#f25c05;transition:width .4s}
.sci-det{margin:12px 0;border:1px solid #e2e8f0;border-radius:12px;padding:10px 14px}.sci-det summary{cursor:pointer;font-weight:700;font-size:13.5px;color:#092c52}
.pass{font-size:12.5px;color:#475569;background:#f8fafc;border-left:3px solid #f25c05;padding:7px 10px;margin:6px 0;white-space:pre-wrap;max-height:130px;overflow:auto;border-radius:0 8px 8px 0}
@media (max-width:700px){.sci-grid{grid-template-columns:1fr 1fr}.sci-grid .span2,.sci-grid .span4{grid-column:span 2}}
/* fenêtres */
.modal{position:fixed;inset:0;background:rgba(9,44,82,.55);z-index:5000;display:flex;align-items:center;justify-content:center;padding:18px}
.box{background:#fff;border-radius:20px;width:min(640px,100%);max-height:88vh;display:flex;flex-direction:column;box-shadow:0 24px 60px rgba(0,0,0,.35);overflow:hidden}
.box.wide{width:min(860px,100%)}
.box-h{display:flex;align-items:center;justify-content:space-between;padding:18px 22px 12px;border-bottom:1px solid #e2e8f0}
.box-h h2{font-size:18px;color:#092c52;font-weight:800}
.box-h .x{background:none;border:none;font-size:26px;line-height:1;color:#64748b;cursor:pointer;border-radius:8px;padding:0 8px}
.box-h .x:hover{background:#f1f5f9}
.box-b{padding:16px 22px 22px;overflow-y:auto}
.tabs{display:flex;gap:6px;margin-bottom:14px}
.tabs button{background:#f1f5f9;border:none;border-radius:50px;padding:8px 18px;font-size:13.5px;font-weight:600;color:#334155;cursor:pointer}
.tabs button.on{background:#092c52;color:#fff}
.row{display:flex;align-items:center;gap:10px;padding:10px 12px;border:1px solid #e2e8f0;border-radius:12px;margin-bottom:8px}
.row .nm{flex:1;min-width:0}
.row .nm b{display:block;font-size:13.5px;color:#0f172a;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.row .nm small{font-size:12px;color:#64748b}
.row button{border:1px solid #cbd5e1;background:#fff;border-radius:8px;padding:6px 11px;font-size:12.5px;cursor:pointer;color:#334155;white-space:nowrap}
.row button:hover{border-color:#f25c05;color:#f25c05}
.row button.dng:hover{border-color:#b3261e;color:#b3261e}
.empty{padding:26px 10px;text-align:center;color:#64748b;font-size:14px}
.viewer{white-space:pre-wrap;font-size:14px;line-height:1.6;color:#0f172a;background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:16px;max-height:52vh;overflow-y:auto}
.vact{display:flex;gap:8px;margin-top:12px}
.btn-o{background:#f25c05;color:#fff;border:none;border-radius:50px;padding:10px 20px;font-size:13.5px;font-weight:700;cursor:pointer}
.btn-o:hover{background:#ff6b00}
.btn-l{background:#fff;color:#092c52;border:1.5px solid #092c52;border-radius:50px;padding:9px 18px;font-size:13.5px;font-weight:700;cursor:pointer}
.btn-l:hover{background:#092c52;color:#fff}
.seg{display:flex;gap:8px;margin:8px 0 10px}
.seg button{flex:1;padding:11px 10px;border-radius:12px;border:1.5px solid #e2e8f0;background:#fff;font-size:13.5px;font-weight:600;color:#334155;cursor:pointer}
.seg button small{font-weight:500;font-size:11.5px;color:#64748b}
.seg button.on{border-color:#f25c05;background:#fff6f0;color:#7c2d05}
.small{font-size:13px;color:#475569;line-height:1.5;margin:6px 0}
.small.ok{color:#157347}.small.err{color:#b3261e}
.keyrow{display:flex;gap:8px;margin-top:6px}
.keyrow input{flex:1;padding:11px 14px;border:1.5px solid #e2e8f0;border-radius:50px;font-size:14px;outline:none;font-family:inherit}
.keyrow input:focus{border-color:#f25c05}
.tools-title{font-size:12.5px;font-weight:700;color:#64748b;text-transform:uppercase;letter-spacing:.5px;margin:6px 2px 8px}
.tools{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:10px}
.tool{background:#092c52;color:#fff;border:none;border-radius:14px;padding:13px 14px;text-align:left;cursor:pointer;display:flex;flex-direction:column;gap:2px;transition:background .2s,transform .15s}
.tool:hover{background:#f25c05;transform:translateY(-2px)}
.tool b{font-size:13.5px}.tool small{font-size:12px;opacity:.8}
.cancelbtn{display:block;margin-top:10px;background:#fff;border:1.5px solid #b3261e;color:#b3261e;border-radius:50px;padding:6px 16px;font-size:12.5px;font-weight:700;cursor:pointer;font-style:normal}
.cancelbtn:hover{background:#b3261e;color:#fff}
.cancelbtn:disabled{opacity:.6;cursor:default}
.scrim{display:none}
@media (max-width:1024px){.action-cards,.tools{grid-template-columns:repeat(2,1fr)}.main-content{padding:16px 22px 16px}}
@media (max-width:820px){
 .login-card{flex-direction:column}
 .left-panel{min-height:380px;padding:28px 24px;flex:none}
 .logo-emines-img{height:62px}.logo-um6p-img{height:76px}.logo-divider{height:68px}.einstein-logo-img{width:110px;height:110px}.brand-title{font-size:36px}
 .right-panel{min-height:auto;margin-left:0;margin-top:-24px;border-radius:28px 28px 0 0;padding:36px 24px 44px}
}
@media (max-width:768px){
 .sidebar{position:fixed;left:0;top:0;transform:translateX(-102%);transition:transform .25s}
 .sidebar.open{transform:none;box-shadow:0 0 40px rgba(0,0,0,.4)}
 .scrim.open{display:block;position:fixed;inset:0;background:rgba(0,0,0,.4);z-index:20}
 .menu-btn{display:flex}
 .main-content{padding:12px 14px}
 .hero-banner{height:140px}.hero-text h1{font-size:21px}
 .action-cards{grid-template-columns:1fr 1fr;gap:10px}.action-card{padding:14px 8px}
 .header-emines-img{height:34px}.header-um6p-img{height:40px}.header-divider{height:32px}
}

/* ---------- thème visuel v3 ---------- */
:root{--navy:#092c52;--orange:#f25c05;--line:#e3e9f2}
.main-content{background:linear-gradient(180deg,#fff 0%,#f6f9fd 100%)}
.sidebar{background:linear-gradient(185deg,#0b3463 0%,#08254a 55%,#061d3b 100%);box-shadow:4px 0 26px rgba(8,37,74,.2)}
.brand-header{padding-bottom:14px;margin-bottom:16px;border-bottom:1px solid rgba(255,255,255,.1)}
.sidebar-brand-title{font-size:23px}
.new-chat-btn{background:linear-gradient(90deg,#f25c05,#ff7b1a);box-shadow:0 8px 20px rgba(242,92,5,.35)}
.nav-item{position:relative;transition:background .15s,transform .15s}
.nav-item:hover{transform:translateX(2px)}
.recent-title{text-transform:uppercase;letter-spacing:.6px;font-size:11px}
.recent-item{transition:background .15s}
.recent-item.on{background:rgba(255,255,255,.14);box-shadow:inset 3px 0 0 var(--orange)}
.hero-banner{border-radius:20px;box-shadow:0 14px 34px rgba(9,44,82,.16)}
.hero-text h1{letter-spacing:-.4px}
.action-card{border:1px solid var(--line);box-shadow:0 2px 10px rgba(15,23,42,.04);border-radius:18px}
.action-card svg{background:#fff1e8;border-radius:14px;padding:9px;width:46px;height:46px;box-sizing:border-box}
.action-card:hover{border-color:#f7b88f}
.tools-title{color:#475569}
.tool{background:#fff;color:var(--navy);border:1px solid var(--line);border-left:4px solid var(--orange);box-shadow:0 2px 10px rgba(15,23,42,.04)}
.tool small{color:#64748b;opacity:1}
.tool:hover{background:#fff7f1;color:var(--navy);transform:translateY(-2px);box-shadow:0 10px 22px rgba(242,92,5,.13)}
.bub{border-radius:18px;line-height:1.6}
.bub.user{background:linear-gradient(135deg,#0f407a,#092c52);box-shadow:0 6px 16px rgba(9,44,82,.22)}
.bub.bot{background:#fff;border:1px solid var(--line);border-left:4px solid var(--orange);box-shadow:0 6px 18px rgba(15,23,42,.06)}
.bub.err{background:#fdecea;border-color:#f3c3be;border-left-color:#b3261e}
.bub.wait{background:#fff7f1;border-color:#fbd9bf;border-left-color:var(--orange)}
.prompt-bar{box-shadow:0 10px 30px rgba(9,44,82,.10);border-color:#d9e2ee}
.send-btn{background:linear-gradient(135deg,#f25c05,#ff7b1a)}
.quick button{border-width:1.5px;border-color:#c9d6e6;color:var(--navy);background:#fff}
.quick button:hover{background:var(--navy);border-color:var(--navy);color:#fff}
.paper{border-radius:16px;box-shadow:0 2px 10px rgba(15,23,42,.04)}
.box{border-radius:20px}
.tabs button.on{background:linear-gradient(135deg,#0f407a,#092c52)}
.toast-message{left:50%;right:auto;bottom:96px;transform:translate(-50%,12px)}
.toast-message.show{transform:translate(-50%,0)}
@media(max-width:820px){.einstein-logo-img{width:90px;height:90px}}
</style>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect x='2' y='2' width='60' height='60' rx='17' fill='%230d3a6b'/%3E%3Cpath d='M19 14v21a13 13 0 0 0 26 0V14' fill='none' stroke='%23fff' stroke-width='6.5' stroke-linecap='round'/%3E%3Ccircle cx='32' cy='26' r='6.2' fill='none' stroke='%23ff7a1a' stroke-width='3.6'/%3E%3C/svg%3E">
</head>
<body>

<div id="intro" class="intro-overlay">
  <video id="introVideo" autoplay muted playsinline preload="auto"><source src="/assets/intro.mp4" type="video/mp4"></video>
  <button type="button" id="skipIntroBtn" class="skip-intro-btn">Passer →</button>
</div>

<!-- ============ CONNEXION ============ -->
<main id="login" class="login-card">
  <section class="left-panel">
    <div class="top-logos">
      <img src="/assets/logo_emines.png" alt="EMINES" class="logo-emines-img">
      <div class="logo-divider"></div>
      <img src="/assets/logo_um6p.png" alt="UM6P" class="logo-um6p-img">
    </div>
    <div class="brand-center">
      <svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Logo U-Research" id="einsteinLogo" class="einstein-logo-img ready"><defs><linearGradient id="lgA" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2b7be0"/><stop offset="1" stop-color="#0a2d57"/></linearGradient></defs><rect x="2" y="2" width="60" height="60" rx="17" fill="url(#lgA)" stroke="rgba(255,255,255,.35)" stroke-width="1.5"/><path d="M19 14v21a13 13 0 0 0 26 0V14" fill="none" stroke="#fff" stroke-width="6.5" stroke-linecap="round"/><circle cx="32" cy="26" r="6.2" fill="none" stroke="#ff7a1a" stroke-width="3.6"/><path d="M36.4 30.4 39.6 33.6" stroke="#ff7a1a" stroke-width="3.6" stroke-linecap="round"/></svg>
      <div class="brand-title"><span class="orange-u">U</span>-Research</div>
      <p class="brand-subtitle">Votre assistant intelligent<br>pour la recherche scientifique</p>
    </div>
  </section>
  <section class="right-panel">
    <div class="welcome-header">
      <h1>Bienvenue sur <span class="highlight">U-Research</span></h1>
      <p>Connectez-vous pour accéder à votre assistant de recherche.</p>
    </div>
    <form id="loginForm" autocomplete="on">
      <div class="input-group">
        <span class="input-icon"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="2" y="4" width="20" height="16" rx="3"/><path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/></svg></span>
        <input type="email" id="email" placeholder="Adresse e-mail institutionnelle (@um6p.ma)" required autocomplete="username">
      </div>
      <div class="input-group">
        <span class="input-icon"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg></span>
        <input type="password" id="password" placeholder="Mot de passe" required autocomplete="current-password">
        <button type="button" class="toggle-password" id="togglePassword" aria-label="Afficher ou masquer le mot de passe"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg></button>
      </div>
      <div class="input-group hidden" id="confirmRow">
        <span class="input-icon"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="11" width="18" height="11" rx="2" ry="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg></span>
        <input type="password" id="confirm" placeholder="Confirmez le mot de passe" autocomplete="new-password">
      </div>
      <div id="loginMsg" class="loginmsg"></div>
      <button type="submit" class="btn-primary" id="loginBtn"><span id="loginBtnTxt">Se connecter</span>
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg></button>
    </form>
    <div class="separator"><span>ou</span></div>
    <a class="forgot-link" id="forgotBtn" role="button" tabindex="0">Mot de passe oublié ?</a>
    <button type="button" class="btn-secondary" id="createAccountBtn">
      <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><line x1="19" y1="8" x2="19" y2="14"/><line x1="22" y1="11" x2="16" y2="11"/></svg>
      Créer un compte
    </button>
  </section>
</main>

<!-- ============ APPLICATION ============ -->
<div id="app" class="app-layout hidden">
  <div id="scrim" class="scrim"></div>
  <aside id="side" class="sidebar">
    <div class="brand-header">
      <svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Logo U-Research" id="sidebarEinstein" class="sidebar-einstein ready"><defs><linearGradient id="lgB" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2b7be0"/><stop offset="1" stop-color="#0a2d57"/></linearGradient></defs><rect x="2" y="2" width="60" height="60" rx="17" fill="url(#lgB)" stroke="rgba(255,255,255,.35)" stroke-width="1.5"/><path d="M19 14v21a13 13 0 0 0 26 0V14" fill="none" stroke="#fff" stroke-width="6.5" stroke-linecap="round"/><circle cx="32" cy="26" r="6.2" fill="none" stroke="#ff7a1a" stroke-width="3.6"/><path d="M36.4 30.4 39.6 33.6" stroke="#ff7a1a" stroke-width="3.6" stroke-linecap="round"/></svg>
      <div class="sidebar-brand-title"><span class="orange-u">U</span>-Research</div>
    </div>
    <button type="button" class="new-chat-btn" id="newChatBtn">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><line x1="12" y1="8" x2="12" y2="14"/><line x1="9" y1="11" x2="15" y2="11"/></svg>
      Nouveau chat
    </button>
    <nav class="nav-menu">
      <button type="button" class="nav-item" id="searchNavBtn"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>Rechercher</button>
      <button type="button" class="nav-item" id="libraryNavBtn"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>Bibliothèque</button>
      <button type="button" class="nav-item" id="sciNavBtn"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3.5 3 14.5 0 18M12 3c-3 3.5-3 14.5 0 18"/></svg>Articles scientifiques</button>
    </nav>
    <div class="recent-section">
      <div class="recent-title">Conversations récentes</div>
      <div id="hist"></div>
    </div>
    <div class="user-profile-wrapper">
      <div class="profile-menu" id="profileMenu">
        <div class="pmail" id="pEmail"></div>
        <button type="button" id="settingsBtn">Moteur d'IA et clé API</button>
        <button type="button" id="logoutBtn">Se déconnecter</button>
      </div>
      <button type="button" class="user-profile-btn" id="profileBtn">
        <div class="user-info"><div class="avatar-badge" id="avatar">U</div><span class="user-name" id="uName">Utilisateur</span></div>
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="6 9 12 15 18 9"/></svg>
      </button>
    </div>
  </aside>

  <main class="main-content" id="main">
    <header class="top-header">
      <button type="button" class="menu-btn" id="menuBtn" aria-label="Menu"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg></button>
      <div class="header-logos">
        <img src="/assets/logo_emines.png" alt="EMINES" class="header-emines-img">
        <div class="header-divider"></div>
        <img src="/assets/logo_um6p.png" alt="UM6P" class="header-um6p-img">
      </div>
    </header>

    <div id="scroller">
      <div id="home">
        <div class="hero-banner"><img src="/assets/pergola.jpg" alt="Pergola UM6P"></div>
        <div class="hero-text">
          <h1>Que souhaitez-vous explorer aujourd'hui ?</h1>
          <p>Interrogez U-Research pour découvrir, apprendre et innover.</p>
        </div>
        <div class="action-cards">
          <button type="button" class="action-card" data-card="resume">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="13" y2="13"/><line x1="8" y1="17" x2="12" y2="17"/><circle cx="15.5" cy="16.5" r="2.5"/><line x1="17.5" y1="18.5" x2="19.5" y2="20.5"/></svg>
            <span>Résumer un<br>article scientifique</span>
          </button>
          <button type="button" class="action-card" data-card="idees">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/></svg>
            <span>Explorer une<br>idée de recherche</span>
          </button>
          <button type="button" class="action-card" data-card="donnees">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><polyline points="4 10 10 6 15 9 20 5"/></svg>
            <span>Analyser des<br>données</span>
          </button>
          <button type="button" class="action-card" data-card="conseils">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>
            <span>Obtenir des conseils<br>académiques</span>
          </button>
        </div>
        <div class="tools-title">Outils d'analyse de documents</div>
        <div class="tools" id="tools">
          <button type="button" class="tool" data-task="resume"><b>Résumé</b><small>d'un PDF</small></button>
          <button type="button" class="tool" data-task="revue"><b>Revue scientifique</b><small>analyse critique</small></button>
          <button type="button" class="tool" data-task="litterature"><b>Revue de littérature</b><small>état de l'art</small></button>
          <button type="button" class="tool" data-task="comparaison"><b>Comparaison</b><small>de 2 à 6 PDF</small></button>
          <button type="button" class="tool" data-sci="articles"><b>Articles scientifiques</b><small>OpenAlex, Semantic Scholar, arXiv</small></button>
        </div>
      </div>
      <div id="msgList"></div>
    </div>

    <div class="composer">
      <div id="modeBar" class="modebar hidden"></div>
      <div id="attached" class="attached"></div>
      <div id="quick" class="quick hidden"></div>
      <label id="fullOpt" class="fullopt hidden"><input type="checkbox" id="fullChk"> Analyse complète (plus lente, plus détaillée)</label>
      <div id="hint" class="hint"></div>
      <form class="prompt-bar" id="promptForm">
        <button type="button" class="attach-btn" id="attachBtn" aria-label="Joindre un fichier" title="Joindre un PDF, un CSV ou un Excel">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21.44 11.05l-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48"/></svg>
        </button>
        <input type="text" id="promptInput" placeholder="Posez votre question ici..." autocomplete="off">
        <button type="submit" class="send-btn" id="sendBtn" aria-label="Envoyer"><svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/></svg></button>
      </form>
      <div class="foot">U-Research peut se tromper : vérifiez les informations importantes dans les documents d'origine.</div>
      <input type="file" id="fileInput" class="hidden" multiple accept=".pdf,.csv,.tsv,.xlsx,.xls,application/pdf">
    </div>
  </main>
</div>

<!-- ============ FENÊTRES ============ -->
<div id="libModal" class="modal hidden"><div class="box wide">
  <div class="box-h"><h2>Bibliothèque</h2><button class="x" data-close="libModal" aria-label="Fermer">×</button></div>
  <div class="box-b">
    <div class="tabs"><button id="tabDocs" class="on">Mes documents</button><button id="tabRes">Mes résultats</button></div>
    <div id="libList"></div>
    <div class="vact"><button class="btn-l" id="libAdd">+ Ajouter un document</button></div>
  </div>
</div></div>


<div id="sciModal" class="modal hidden"><div class="box wide">
  <div class="box-h"><h2>Recherche scientifique</h2><button class="x" data-close="sciModal" aria-label="Fermer">×</button></div>
  <div class="box-b">
    <div class="tabs"><button id="sTabArt" class="on">Articles</button><button id="sTabThe">Thèses EMINES</button><button id="sTabVei">Veille</button><button id="sTabInd">Indicateurs</button></div>

    <div id="paneArt">
      <div class="sci-grid">
        <label class="span4">Sujet<input id="fQ" placeholder="ex. flottation du phosphate, machine learning, supply chain..." autocomplete="off"></label>
        <label class="span2">Auteur<input id="fAuthor" placeholder="ex. Nom Prénom"></label>
        <label class="span2">Université / institution<input id="fInst" placeholder="ex. Mohammed VI Polytechnic University"></label>
        <label>DOI<input id="fDoi" placeholder="10.xxxx/..."></label>
        <label>Année de<input id="fFrom" type="number" min="1900" max="2100" placeholder="2020"></label>
        <label>Année à<input id="fTo" type="number" min="1900" max="2100" placeholder="2026"></label>
        <label>Citations minimum<input id="fCit" type="number" min="0" placeholder="0"></label>
        <label class="span2">Trier par<select id="fSort"><option value="relevance">Pertinence</option><option value="citations">Nombre de citations (impact)</option><option value="recent">Plus récents</option></select></label>
        <label class="span2">Nombre de résultats<select id="fLimit"><option>10</option><option selected>15</option><option>25</option></select></label>
      </div>
      <div class="srcs"><span>Sources :</span><label><input type="checkbox" class="fsrc" value="openalex" checked>OpenAlex</label><label><input type="checkbox" class="fsrc" value="semantic" checked>Semantic Scholar</label><label><input type="checkbox" class="fsrc" value="arxiv" checked>arXiv</label><label><input type="checkbox" class="fsrc" value="hal" checked>HAL (thèses)</label><label><input type="checkbox" class="fsrc" value="scopus" id="srcScopus">ScienceDirect / Scopus <small id="kScopusTag">(clé requise)</small></label><label><input type="checkbox" class="fsrc" value="springer" id="srcSpringer">Springer <small id="kSpringerTag">(clé requise)</small></label></div>
      <div class="sci-act"><button class="btn-o" id="fGo">Rechercher</button><button class="btn-l" id="fSyn">Synthèse par l'IA</button><button class="btn-l" id="fWatch">Suivre ce sujet</button></div>
      <div id="artOut"></div>
    </div>

    <div id="paneThe" class="hidden">
      <div class="sci-box" style="white-space:normal">L'agent cherche <b>automatiquement</b> les thèses et travaux des chercheurs EMINES / UM6P sur OpenAlex et HAL (thèses), et aussi sur ScienceDirect (Scopus) et Springer dès que vous ajoutez leurs clés gratuites (section plus bas). Il vous dit ensuite si votre piste existe déjà.</div>
      <h3 style="font-size:15px;color:#092c52;margin:6px 0">Cette piste existe-t-elle déjà chez EMINES ?</h3>
      <textarea id="thQ" class="sci-ta" placeholder="Décrivez votre idée ou votre sujet : ex. « optimisation de la flottation du phosphate par apprentissage automatique »"></textarea>
      <div class="sci-act"><button class="btn-o" id="thGo">Vérifier chez EMINES</button><button class="btn-l" id="thPdf">Vérifier à partir d'un PDF</button></div>
      <div id="thOut"></div>
      <details class="sci-det" id="thKeys"><summary>Brancher ScienceDirect et Springer (clés gratuites)</summary>
        <div class="sci-box" style="white-space:normal;margin-top:8px">Ces deux sites demandent une clé gratuite, à créer une seule fois avec l'adresse e-mail UM6P : <b>Elsevier</b> (ScienceDirect/Scopus) sur dev.elsevier.com, <b>Springer Nature</b> sur dev.springernature.com. Collez ensuite chaque clé ci-dessous. Sans accès institutionnel UM6P, on obtient les titres et les résumés, pas les textes complets.</div>
        <div class="sci-grid"><label class="span3">Clé Elsevier (ScienceDirect / Scopus)<input id="kScopus" type="password" autocomplete="off" placeholder="collez la clé ici"></label><label><span>&nbsp;</span><button class="btn-l" id="kScopusSave">Enregistrer</button></label>
        <label class="span3">Clé Springer Nature<input id="kSpringer" type="password" autocomplete="off" placeholder="collez la clé ici"></label><label><span>&nbsp;</span><button class="btn-l" id="kSpringerSave">Enregistrer</button></label></div>
        <div id="kStatus" class="meta"></div>
      </details>
      <details class="sci-det"><summary>Thèses EMINES en PDF sur cet ordinateur (facultatif)</summary>
        <div class="sci-box" id="thStatus" style="margin-top:8px">Chargement…</div>
        <div class="sci-act"><button class="btn-l" id="thAdd">+ Ajouter des thèses (PDF)</button><button class="btn-l" id="thRe">Relire les thèses</button><button class="btn-l" id="thFind">Chercher dans ces thèses seulement</button></div>
        <div id="thFiles"></div>
      </details>
    </div>

    <div id="paneInd" class="hidden">
      <div class="empty" style="text-align:left">h-index d'un chercheur : écrivez son prénom et son nom. L'agent vérifie le nom mot par mot et ne donne que le h-index de la personne qui correspond exactement.</div>
      <div class="ind-row">
        <label>Chercheur (prénom + nom)<input id="indAuthor" placeholder="ex. Marie Curie" autocomplete="off"></label>
                <label>Établissement (facultatif, si plusieurs homonymes)<input id="indInst" placeholder="ex. UM6P" autocomplete="off"></label>
        <button class="btn-o" id="indGo">Afficher</button>
      </div>
      <div id="indOut"></div>
    </div>
    <div id="paneVei" class="hidden">
      <div class="empty" id="veiHelp">Dans l'onglet « Articles », saisissez un sujet puis cliquez sur « Suivre ce sujet ». Revenez ici pour voir les nouveaux articles publiés depuis la dernière visite.</div>
      <div id="veiList"></div><div id="veiOut"></div>
    </div>
  </div>
</div></div>

<div id="searchModal" class="modal hidden"><div class="box">
  <div class="box-h"><h2>Rechercher</h2><button class="x" data-close="searchModal" aria-label="Fermer">×</button></div>
  <div class="box-b"><input id="searchInput" class="sinput" placeholder="Tapez un mot : conversation, document ou résultat..." autocomplete="off"><div id="searchRes"></div></div>
</div></div>

<div id="viewModal" class="modal hidden"><div class="box wide">
  <div class="box-h"><h2 id="viewTitle">Résultat</h2><button class="x" data-close="viewModal" aria-label="Fermer">×</button></div>
  <div class="box-b"><div id="viewBody" class="viewer"></div>
    <div class="vact"><button class="btn-o" id="viewCopy">Copier</button><button class="btn-l" id="viewDl">Télécharger (.txt)</button></div></div>
</div></div>

<div id="setModal" class="modal hidden"><div class="box">
  <div class="box-h"><h2>Moteur d'IA</h2><button class="x" data-close="setModal" aria-label="Fermer">×</button></div>
  <div class="box-b">
    <div class="small">Llama 3.2 3B tourne sur votre PC (léger : environ 2 Go) : gratuit, sans clé et sans internet.</div>
    <div id="engMsg" class="small"></div>
  </div>
</div></div>

<div id="toast" class="toast-message"></div>

<script>
const $ = id => document.getElementById(id);
const MAX = 6;
const TASKS = {resume: "Résumer", revue: "Revue scientifique", litterature: "Revue de littérature", comparaison: "Comparer"};
const LABEL = {resume: "Résume ce document.", revue: "Fais une revue scientifique de ce document.", litterature: "Fais la revue de littérature de ce document.", comparaison: "Compare ces documents."};
const MODES = {
  idees: {label: "Explorer une idée de recherche", ph: "Décrivez votre idée ou votre sujet de recherche..."},
  donnees: {label: "Analyser des données", ph: "Joignez un fichier CSV ou Excel, puis posez votre question..."},
  conseils: {label: "Conseils académiques", ph: "Posez votre question (méthodologie, rédaction, bibliographie...)"}
};

async function post(path, obj) {
  const r = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(obj || {})});
  let d = {}; try { d = await r.json(); } catch (e) {}
  if (!r.ok && !d.error) d.error = "Erreur " + r.status;
  d._status = r.status; return d;
}
async function get(path) {
  const r = await fetch(path); let d = {}; try { d = await r.json(); } catch (e) {}
  d._status = r.status; return d;
}
const norm = t => t.toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");
let toastTimer = null;
function toast(text) { const t = $("toast"); t.textContent = text; t.classList.add("show"); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 4200); }
function setHint(t) { $("hint").textContent = t || ""; }
function fmtSize(n) { return n > 1048576 ? (n / 1048576).toFixed(1) + " Mo" : Math.max(1, Math.round(n / 1024)) + " Ko"; }
function fmtDate(t) { return new Date(t * 1000).toLocaleDateString("fr-FR", {day: "2-digit", month: "short", year: "numeric"}); }
const isPdf = f => f.kind !== "data";

/* ================= vidéo d'introduction ================= */
function closeIntro() { $("intro").classList.add("gone"); try { $("introVideo").pause(); } catch (e) {} try { sessionStorage.setItem("introSeen", "1"); } catch (e) {} }
try { if (sessionStorage.getItem("introSeen")) closeIntro(); } catch (e) {}
$("introVideo").addEventListener("ended", closeIntro);
$("introVideo").addEventListener("error", closeIntro);
$("skipIntroBtn").addEventListener("click", closeIntro);
try { const p = $("introVideo").play(); if (p && p.catch) p.catch(closeIntro); } catch (e) {}

/* le logo est maintenant un dessin vectoriel (SVG) */
function whiten() {}
whiten($("einsteinLogo"));

/* ================= fenêtres ================= */
function openModal(id) { $(id).classList.remove("hidden"); }
function closeModal(id) { $(id).classList.add("hidden"); }
document.querySelectorAll("[data-close]").forEach(b => b.addEventListener("click", () => closeModal(b.dataset.close)));
document.querySelectorAll(".modal").forEach(m => m.addEventListener("mousedown", e => { if (e.target === m) m.classList.add("hidden"); }));
document.addEventListener("keydown", e => { if (e.key === "Escape") document.querySelectorAll(".modal").forEach(m => m.classList.add("hidden")); });

/* ================= connexion ================= */
let creating = false;
function loginMsg(t, info) { const m = $("loginMsg"); m.textContent = t || ""; m.className = "loginmsg" + (info ? " info" : ""); }
function setCreating(on) {
  creating = on; $("confirmRow").classList.toggle("hidden", !on); $("confirm").value = "";
  $("loginBtnTxt").textContent = on ? "Créer mon compte" : "Se connecter";
  $("createAccountBtn").lastChild.textContent = on ? " J'ai déjà un compte" : " Créer un compte";
  $("password").autocomplete = on ? "new-password" : "current-password";
}
$("togglePassword").addEventListener("click", () => { const p = $("password"); p.type = p.type === "password" ? "text" : "password"; });
$("forgotBtn").addEventListener("click", e => { e.preventDefault(); toast("La réinitialisation par e-mail n'est pas disponible : les comptes sont enregistrés sur cet ordinateur. Contactez l'équipe du projet pour réinitialiser votre mot de passe."); });
$("createAccountBtn").addEventListener("click", () => {
  if (creating) { setCreating(false); loginMsg(""); return; }
  setCreating(true); loginMsg("Saisissez votre e-mail UM6P, choisissez un mot de passe (8 caractères minimum), puis confirmez-le.", true); $("email").focus();
});
$("loginForm").addEventListener("submit", async e => {
  e.preventDefault(); loginMsg("");
  const email = $("email").value.trim(), password = $("password").value;
  if (creating) {
    const d = await post("/api/register", {email, password, confirm: $("confirm").value});
    if (d.ok) startApp(); else loginMsg(d.error);
    return;
  }
  const d = await post("/api/login", {email, password});
  if (d.status === "ok") startApp();
  else if (d.status === "new") { setCreating(true); loginMsg("Première connexion : choisissez un mot de passe (8 caractères minimum) puis confirmez-le.", true); }
  else loginMsg(d.error || "Erreur de connexion.");
});
$("logoutBtn").addEventListener("click", async () => { await post("/api/logout"); try { sessionStorage.removeItem("introSeen"); } catch (e) {} location.reload(); });

/* ================= état de l'application ================= */
let conv = null;            // {id, title, mode, messages:[{role, content, files?, filename?, err?}]}
let convs = [];
let files = [];             // documents joints : {id, name, size, kind, fresh}
let readIds = new Set();
const live = {};            // conversations en cours de traitement (elles continuent même si on change de chat)
const busy = () => !!(conv && conv.wait);
function guard() { if (busy()) { toast("Un traitement est en cours dans cette conversation. Cliquez sur « Nouveau chat » pour continuer en parallèle."); return true; } return false; }
const attachedMap = {};   // documents joints, retenus pour chaque conversation
function stash() { if (conv) attachedMap[conv.id] = files; }
let pending = null;         // action lancée depuis une carte : "resume" ou "donnees"

const newId = () => (window.crypto && crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2, 8));
function newConv() { stash(); conv = {id: newId(), title: "", mode: null, messages: []}; files = []; pending = null; renderAll(); setHint(""); $("promptInput").focus(); }
function openConv(c) {
  stash(); conv = live[c.id] || JSON.parse(JSON.stringify(c)); conv.mode = conv.mode || null; files = attachedMap[conv.id] || []; pending = null; renderAll(); sideOpen(false);
}
async function reattach(c) {  // retrouve dans la bibliothèque les documents cités par une ancienne conversation
  const names = [...new Set(c.messages.flatMap(m => m.files || []))]; if (!names.length) return;
  const d = await get("/api/library"); if (d._status !== 200 || conv !== c || files.length) return;
  libData = d;
  names.forEach(n => { const f = d.docs.find(x => x.name === n); if (f && files.length < MAX && !files.some(y => y.id === f.id)) files.push({id: f.id, name: f.name, size: f.size, kind: f.kind, fresh: false}); });
  renderAttached();
  setHint(files.length ? "" : "Les documents de cette conversation ne sont plus dans la bibliothèque : joignez-les à nouveau (trombone).");
}

async function startApp() {
  const me = await get("/api/me");
  if (!me.logged) { $("login").classList.remove("hidden"); $("app").classList.add("hidden"); return; }
  closeIntro();
  $("login").classList.add("hidden"); $("app").classList.remove("hidden");
  const nm = me.name || me.email;
  $("uName").textContent = nm; $("pEmail").textContent = me.email;
  $("avatar").textContent = nm.split(/\s+/).filter(Boolean).slice(0, 2).map(s => s[0].toUpperCase()).join("") || "U";
  whiten($("sidebarEinstein"));
  showEngine(me.engine, me.model);
  if (me.engine === "local") { post("/api/engine", {engine: "local"}).then(() => { pollEngine(); toast("Le modèle sur votre PC se prépare : vous pouvez déjà écrire, la réponse arrivera dès qu'il est prêt."); }); }
  const h = await get("/api/convs"); convs = h.convs || [];
  newConv();
}
function setMsg(el, text, cls) { el.textContent = text || ""; el.className = "small" + (cls ? " " + cls : ""); }

/* ================= menu latéral ================= */
function sideOpen(on) { $("side").classList.toggle("open", on); $("scrim").classList.toggle("open", on); }
$("menuBtn").addEventListener("click", () => sideOpen(true));
$("scrim").addEventListener("click", () => sideOpen(false));
$("newChatBtn").addEventListener("click", () => { newConv(); sideOpen(false); });
$("libraryNavBtn").addEventListener("click", () => { sideOpen(false); openLibrary("docs"); });
$("searchNavBtn").addEventListener("click", async () => {
  sideOpen(false); openModal("searchModal"); $("searchInput").value = ""; runSearch(); $("searchInput").focus();
  const d = await get("/api/library"); if (d._status === 200) { libData = d; runSearch(); }
});
$("searchInput").addEventListener("input", runSearch);
function srow(icon, title, sub, btn, fn) {
  const r = document.createElement("div"); r.className = "row";
  const nm = document.createElement("div"); nm.className = "nm"; nm.innerHTML = "<b></b><small></small>";
  nm.firstChild.textContent = icon + " " + title; nm.lastChild.textContent = sub; r.append(nm);
  const b = document.createElement("button"); b.textContent = btn; b.addEventListener("click", fn); r.append(b); return r;
}
function runSearch() {
  const raw = $("searchInput").value.trim(), q = norm(raw), box = $("searchRes"); box.innerHTML = "";
  const info = t => { const e = document.createElement("div"); e.className = "empty"; e.textContent = t; box.append(e); };
  if (!q) { info("Tapez un mot pour retrouver une ancienne conversation, un document de la bibliothèque ou un résultat enregistré."); return; }
  let n = 0;
  convs.forEach(c => {
    let snip = "";
    if (!norm(c.title).includes(q)) { const m = c.messages.find(m => norm(m.content).includes(q)); if (!m) return;
      const i = norm(m.content).indexOf(q); snip = "…" + m.content.slice(Math.max(0, i - 35), i + 70).replace(/\s+/g, " ") + "…"; }
    box.append(srow("💬", c.title, snip || "Conversation", "Ouvrir", () => { closeModal("searchModal"); openConv(c); })); n++;
  });
  libData.docs.filter(d => norm(d.name).includes(q)).forEach(d => { box.append(srow(d.kind === "data" ? "📊" : "📄", d.name, "Document de la bibliothèque", "Joindre", () => { if (attach(d)) { closeModal("searchModal"); toast("« " + d.name + " » joint à la conversation."); } })); n++; });
  libData.results.filter(r => norm(r.name).includes(q)).forEach(r => { box.append(srow("📝", r.name, "Résultat enregistré", "Voir", () => viewResult(r.name))); n++; });
  if (!n) info("Aucun résultat pour « " + raw + " ».");
}

function renderHist() {
  const box = $("hist"); box.innerHTML = "";
  if (!convs.length) { const e = document.createElement("div"); e.className = "recent-empty"; e.textContent = "Aucune conversation pour le moment."; box.append(e); return; }
  const wrap = document.createElement("div"); wrap.className = "recent-list"; box.append(wrap);
  convs.forEach(c => {
    const it = document.createElement("div"); it.className = "recent-item" + (conv && c.id === conv.id ? " on" : ""); it.tabIndex = 0;
    it.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>';
    const t = document.createElement("span"); t.textContent = c.title; it.append(t);
    if (live[c.id]) { const sp = document.createElement("em"); sp.className = "spin"; sp.textContent = "en cours…"; sp.style.fontStyle = "normal"; it.append(sp); }
    const x = document.createElement("button"); x.className = "del"; x.textContent = "×"; x.title = "Supprimer cette conversation";
    x.addEventListener("click", async e => { e.stopPropagation(); if (live[c.id]) { toast("Cette conversation est en cours de traitement."); return; }
      await post("/api/conv/delete", {id: c.id}); convs = convs.filter(k => k.id !== c.id); if (conv.id === c.id) newConv(); else renderHist(); });
    it.append(x);
    it.addEventListener("click", () => openConv(c));
    wrap.append(it);
  });
}

/* ================= profil, moteur d'IA, clé ================= */
$("profileBtn").addEventListener("click", e => { e.stopPropagation(); $("profileMenu").classList.toggle("open"); });
document.addEventListener("click", e => { if (!$("profileMenu").contains(e.target)) $("profileMenu").classList.remove("open"); });
$("settingsBtn").addEventListener("click", () => { $("profileMenu").classList.remove("open"); openSettings(); });
function openSettings() { openModal("setModal"); pollEngine(); }
let engine = "local", enginePoll = null;
let localSize = "3b";
function showEngine(e, size) { if (size) localSize = size; engine = "local"; }
async function pollEngine() {
  clearTimeout(enginePoll);
  const s = await get("/api/engine");
  if (s.engine !== "local") return;
  if (s.state === "working") { setMsg($("engMsg"), s.message + (s.pct ? " (" + s.pct + " %)" : ""), ""); enginePoll = setTimeout(pollEngine, 1500); }
  else if (s.state === "ready") {
    let t = s.message + " Gratuit et sans limite.";
    const p = s.perf || {};
    if (p.tps) {
      t += " Vitesse mesurée : " + p.tps + " jetons/s (≈ " + Math.round(p.tps * 0.7) + " mots/s).";
      if (p.card) t += p.card === "aucune" ? " Carte graphique NVIDIA : aucune détectée." : " Carte détectée : " + p.card + ".";
      if (p.gpu !== null && p.gpu !== undefined) t += p.gpu >= 90 ? " Votre carte graphique est utilisée : c'est le mode rapide." : " Votre PC calcule surtout avec le processeur : c'est le mode lent, une carte graphique NVIDIA irait 5 à 10 fois plus vite.";
    }
    setMsg($("engMsg"), t, "ok");
  }
  else if (s.state === "error") setMsg($("engMsg"), s.message, "err");
  else setMsg($("engMsg"), (s.label || "Llama 3.2 3B") + " sélectionné sur votre PC. Il se préparera au premier usage.", "");
}

/* ================= bibliothèque ================= */
let libTab = "docs", libData = {docs: [], results: []};
async function openLibrary(tab) { libTab = tab || libTab; openModal("libModal"); await loadLib(); }
async function loadLib() { const d = await get("/api/library"); if (d._status === 200) libData = d; renderLib(); }
$("tabDocs").addEventListener("click", () => { libTab = "docs"; renderLib(); });
$("tabRes").addEventListener("click", () => { libTab = "res"; renderLib(); });
$("libAdd").addEventListener("click", () => { libOnly = true; $("fileInput").click(); });
function renderLib() {
  $("tabDocs").classList.toggle("on", libTab === "docs"); $("tabRes").classList.toggle("on", libTab === "res");
  $("libAdd").classList.toggle("hidden", libTab !== "docs");
  const box = $("libList"); box.innerHTML = "";
  const list = libTab === "docs" ? libData.docs : libData.results;
  if (!list.length) { const e = document.createElement("div"); e.className = "empty"; e.textContent = libTab === "docs" ? "Aucun document pour le moment. Ajoutez des PDF (thèses, articles) ou des fichiers CSV/Excel : ils restent ici pour vos prochaines conversations." : "Aucun résultat enregistré. Vos résumés et revues apparaîtront ici après chaque analyse."; box.append(e); return; }
  list.forEach(it => {
    const r = document.createElement("div"); r.className = "row";
    const nm = document.createElement("div"); nm.className = "nm"; nm.innerHTML = "<b></b><small></small>";
    nm.firstChild.textContent = (libTab === "docs" ? (it.kind === "data" ? "📊 " : "📄 ") : "📝 ") + it.name; nm.lastChild.textContent = fmtSize(it.size) + " · " + fmtDate(it.date);
    r.append(nm);
    const mk = (txt, fn, cls) => { const b = document.createElement("button"); b.textContent = txt; if (cls) b.className = cls; b.addEventListener("click", fn); r.append(b); };
    if (libTab === "docs") {
      mk("Joindre", () => { if (attach(it)) { closeModal("libModal"); toast("« " + it.name + " » joint à la conversation."); } });
    } else {
      mk("Voir", () => viewResult(it.name));
    }
    mk("Supprimer", async () => {
      if (!confirm("Supprimer « " + it.name + " » définitivement ?")) return;
      await post("/api/library/delete", libTab === "docs" ? {id: it.id} : {kind: "result", name: it.name});
      if (libTab === "docs") { files = files.filter(f => f.id !== it.id); renderAttached(); }
      loadLib();
    }, "dng");
    box.append(r);
  });
}
function attach(d) {
  if (files.some(f => f.id === d.id)) return true;
  if (files.length >= MAX) { setHint("Maximum " + MAX + " documents par conversation."); toast("Maximum " + MAX + " documents par conversation."); return false; }
  files.push({id: d.id, name: d.name, size: d.size, kind: d.kind, fresh: true}); renderAttached(); return true;
}
let viewing = null;
async function viewResult(name) {
  const d = await get("/api/library/result?name=" + encodeURIComponent(name));
  if (!d.content) { toast(d.error || "Résultat introuvable."); return; }
  viewing = d; $("viewTitle").textContent = d.name; $("viewBody").textContent = d.content; openModal("viewModal");
}
function downloadText(name, text) { const l = document.createElement("a"); l.href = URL.createObjectURL(new Blob([text], {type: "text/plain;charset=utf-8"})); l.download = name; document.body.append(l); l.click(); l.remove(); }
$("viewDl").addEventListener("click", () => viewing && downloadText(viewing.name, viewing.content));
$("viewCopy").addEventListener("click", async () => { try { await navigator.clipboard.writeText(viewing.content); toast("Copié dans le presse-papiers."); } catch (e) { toast("Sélectionnez le texte puis Ctrl+C."); } });

/* ================= affichage de la conversation ================= */
function inlineMd(el, text) {
  String(text).split(/(\*\*[^*]+\*\*|`[^`]+`)/).forEach(p => {
    if (!p) return;
    if (p.startsWith("**") && p.endsWith("**") && p.length > 4) el.append(mk("b", "", p.slice(2, -2)));
    else if (p.startsWith("`") && p.endsWith("`") && p.length > 2) el.append(mk("code", "", p.slice(1, -1)));
    else el.append(document.createTextNode(p));
  });
}
const MD_HEADS = /^(points communs|diff[ée]rences principales|compl[ée]mentarit[ée]s ou contradictions|sources( \(.*\))?)\s*:?$/i;
function mdTable(rows) {
  const cells = l => { let s = l.trim(); if (s.startsWith("|")) s = s.slice(1); if (s.endsWith("|")) s = s.slice(0, -1); return s.split("|").map(x => x.trim()); };
  const wrap = mk("div", "tbl-wrap"), t = mk("table", "mdt"), th = mk("thead"), tb = mk("tbody"), hr = mk("tr");
  cells(rows[0]).forEach(c => { const h = mk("th"); inlineMd(h, c); hr.append(h); }); th.append(hr);
  rows.slice(2).forEach(r => { const tr = mk("tr"); cells(r).forEach((c, i) => { const td = mk(i === 0 ? "th" : "td", i === 0 ? "rh" : ""); inlineMd(td, c); tr.append(td); }); tb.append(tr); });
  t.append(th, tb); wrap.append(t); return wrap;
}
function renderMd(text) {
  const root = mk("div", "md"), L = String(text || "").replace(/\r/g, "").split("\n"), isRow = l => /^\s*\|.*\|\s*$/.test(l);
  let i = 0;
  while (i < L.length) {
    const l = L[i], t = l.trim();
    if (!t) { i++; continue; }
    if (isRow(l) && i + 1 < L.length && /^\s*\|[\s:|-]+\|\s*$/.test(L[i + 1])) {
      const rows = []; while (i < L.length && isRow(L[i])) rows.push(L[i++]); root.append(mdTable(rows)); continue;
    }
    let m;
    if ((m = t.match(/^(#{1,4})\s+(.*)$/))) { const h = mk(m[1].length === 1 ? "h3" : "h4"); inlineMd(h, m[2]); root.append(h); i++; continue; }
    if (/^-{3,}$/.test(t)) { root.append(mk("hr")); i++; continue; }
    const plain = t.replace(/\*\*/g, "");
    if (MD_HEADS.test(plain) || (/^\d+\.\s+\S/.test(plain) && plain.length <= 95 && !/[.;,]$/.test(plain))) { const h = mk("h4"); inlineMd(h, t.replace(/^\d+\.\s+/, (x) => x)); root.append(h); i++; continue; }
    if (/^[-*•]\s+/.test(t)) {
      const ul = mk("ul"); while (i < L.length && /^\s*[-*•]\s+/.test(L[i])) { const li = mk("li"); inlineMd(li, L[i].replace(/^\s*[-*•]\s+/, "")); ul.append(li); i++; } root.append(ul); continue;
    }
    const p = mk("p"); let first = true;
    while (i < L.length && L[i].trim() && !isRow(L[i]) && !/^\s*[-*•]\s+/.test(L[i]) && !/^#{1,4}\s/.test(L[i].trim()) && !/^-{3,}$/.test(L[i].trim())) {
      if (!first) p.append(document.createElement("br")); inlineMd(p, L[i].trim()); first = false; i++;
      if (MD_HEADS.test(L[i] ? L[i].trim().replace(/\*\*/g, "") : "x")) break;
    }
    root.append(p);
  }
  return root;
}
function bubble(m) {
  const b = document.createElement("div"), md = m.role !== "user" && !m.err;
  b.className = "bub " + (m.role === "user" ? "user" : "bot") + (m.err ? " err" : "") + (md ? " md" : "");
  if (m.files && m.files.length) {   // documents envoyés : on peut les rouvrir à tout moment (ils restent dans la Bibliothèque)
    const f = document.createElement("span"); f.className = "fl"; f.append("📎 ");
    m.files.forEach((n, i) => { if (i) f.append(", "); const a = document.createElement("a"); a.textContent = n; a.href = "/api/library/file?name=" + encodeURIComponent(n); a.target = "_blank"; a.rel = "noopener"; a.title = "Ouvrir le document envoyé"; f.append(a); });
    b.append(f);
  }
  if (md) b.append(renderMd(m.content)); else b.append(document.createTextNode(m.content));
  return b;
}
function addActions(m) {
  const a = document.createElement("div"); a.className = "acts";
  const c = document.createElement("button"); c.textContent = "Copier";
  c.addEventListener("click", async () => { try { await navigator.clipboard.writeText(m.content); c.textContent = "Copié !"; } catch (e) { c.textContent = "Sélectionnez le texte"; } setTimeout(() => c.textContent = "Copier", 2200); });
  a.append(c);
  if (m.filename) { const d = document.createElement("button"); d.textContent = "Télécharger (.txt)"; d.addEventListener("click", () => downloadText(m.filename, m.content)); a.append(d); }
  return a;
}
let lastView = {id: null, n: 0};
function renderMessages() {
  const sc = $("scroller"), box = $("msgList");
  const near = sc.scrollHeight - sc.scrollTop - sc.clientHeight < 90, prev = sc.scrollTop;   // l'utilisateur a-t-il remonté la conversation ?
  box.innerHTML = "";
  conv.messages.forEach(m => { box.append(bubble(m)); if (m.role === "assistant" && !m.err) box.append(addActions(m)); });
  if (conv.wait) {
    const w = document.createElement("div"); w.className = "bub bot wait";
    const t = document.createElement("span"); t.className = "wt"; t.textContent = waitText(conv); w.append(t);
    if (conv.cancelable) { const x = document.createElement("button"); x.className = "cancelbtn"; const chat = conv.cancelKind === "chat"; x.textContent = chat ? "Arrêter la réponse" : "Arrêter l'analyse";
      const cid = conv.id;
      x.addEventListener("click", async () => { x.disabled = true; x.textContent = "Arrêt en cours..."; await post("/api/cancel", chat ? {scope: "chat", conv: cid} : {scope: "job"}); }); w.append(x); }
    box.append(w);
  }
  const n = conv.messages.length, grew = lastView.id !== conv.id || n > lastView.n;   // nouveau message ou autre discussion : on descend
  lastView = {id: conv.id, n: n};
  sc.scrollTop = (grew || near) ? sc.scrollHeight : prev;   // sinon on laisse l'utilisateur lire plus haut
}
function chip(text, cls, onX, title) {
  const c = document.createElement("div"); c.className = "chip " + (cls || "");
  const n = document.createElement("span"); n.textContent = text; c.append(n);
  if (onX) { const x = document.createElement("button"); x.type = "button"; x.textContent = "×"; x.title = title || "Retirer"; x.addEventListener("click", onX); c.append(x); }
  return c;
}
function renderAttached() {
  const mb = $("modeBar"); mb.innerHTML = "";
  if (conv.mode) { mb.append(chip("Mode : " + MODES[conv.mode].label, "", () => { conv.mode = null; renderAll(); }, "Quitter ce mode")); mb.classList.remove("hidden"); } else mb.classList.add("hidden");
  const box = $("attached"); box.innerHTML = "";
  files.forEach((f, i) => box.append(chip((isPdf(f) ? "📄 " : "📊 ") + f.name, "file", () => { files.splice(i, 1); renderAll(); })));
  const pdfs = files.filter(isPdf), q = $("quick"); q.innerHTML = "";
  const mk = (txt, fn) => { const b = document.createElement("button"); b.type = "button"; b.textContent = txt; b.addEventListener("click", fn); q.append(b); };
  if (conv.messages.length && !busy()) {   // les propositions restent visibles pendant toute la conversation
    Object.keys(TASKS).forEach(k => mk(TASKS[k], () => startTask(k)));
    Object.keys(MODES).forEach(k => mk(MODES[k].label, () => card(k)));
    q.classList.remove("hidden");
  } else if (pdfs.length && !busy()) {
    Object.keys(TASKS).forEach(k => { if (k === "comparaison" && pdfs.length < 2) return; mk(TASKS[k], () => runTask(k, LABEL[k])); });
    q.classList.remove("hidden");
  } else q.classList.add("hidden");
  $("fullOpt").classList.toggle("hidden", !(pdfs.length && !busy()));
}
function renderAll() {
  $("home").classList.toggle("hidden", conv.messages.length > 0);
  document.querySelectorAll(".action-card").forEach(c => c.classList.toggle("on", c.dataset.card === conv.mode));
  $("promptInput").placeholder = conv.mode ? MODES[conv.mode].ph : "Posez votre question ici...";
  renderMessages(); renderAttached(); renderHist(); updateSend();
}
function updateSend() { $("sendBtn").classList.toggle("off", busy() || !$("promptInput").value.trim()); $("sendBtn").title = busy() ? "Traitement en cours..." : "Envoyer"; }
$("promptInput").addEventListener("input", updateSend);

/* ================= cartes d'action ================= */
document.querySelectorAll(".action-card").forEach(c => c.addEventListener("click", () => card(c.dataset.card)));

/* ================= articles scientifiques, thèses EMINES, veille ================= */
function mk(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function safeUrl(u) { return /^https?:\/\//i.test(u || "") ? u : ""; }
function mdLite(text) {
  const box = mk("div", "sci-box");
  String(text || "").split("**").forEach((part, i) => { const sp = mk(i % 2 ? "b" : "span", "", part); box.append(sp); });
  return box;
}
let sciPane = "art", lastPapers = [], lastTopic = "", thTimer = null;
function sciShow(p) {
  sciPane = p;
  [["art", "paneArt", "sTabArt"], ["the", "paneThe", "sTabThe"], ["vei", "paneVei", "sTabVei"], ["ind", "paneInd", "sTabInd"]].forEach(([k, pane, tab]) => {
    $(pane).classList.toggle("hidden", k !== p); $(tab).classList.toggle("on", k === p);
  });
  clearInterval(thTimer);
  if (p === "the" || p === "art") loadSources();
  if (p === "the") { loadTheses(); thTimer = setInterval(() => { if ($("sciModal").classList.contains("hidden")) clearInterval(thTimer); else loadTheses(true); }, 2500); }
  if (p === "vei") loadVeille();
}
function openSci(p) { sideOpen(false); openModal("sciModal"); sciShow(p); }
$("sciNavBtn").addEventListener("click", () => openSci("art"));
document.querySelectorAll(".tool[data-sci]").forEach(c => c.addEventListener("click", () => openSci(c.dataset.sci === "theses" ? "the" : "art")));
$("sTabArt").addEventListener("click", () => sciShow("art"));
$("sTabThe").addEventListener("click", () => sciShow("the"));
$("sTabVei").addEventListener("click", () => sciShow("vei"));
$("sTabInd").addEventListener("click", () => sciShow("ind"));
async function runIndicators(author, hint) {
  const out = $("indOut"); out.innerHTML = "";
  if (!author) { out.append(mk("div", "empty", "Saisissez le nom d'un chercheur.")); return; }
  out.append(mk("div", "empty", "Vérification du nom et lecture du h-index en cours…")); $("indGo").disabled = true;
  const d = await post("/api/indicators", {author: author, hint: hint || ""}); $("indGo").disabled = false;
  out.innerHTML = ""; if (d.error) { out.append(mk("div", "sci-note", d.error)); return; }
  const box = mk("div", "bub bot md"); box.style.maxWidth = "100%"; box.append(renderMd(d.text)); out.append(box);
}
$("indGo").addEventListener("click", () => runIndicators($("indAuthor").value.trim(), $("indInst").value.trim()));

function artQuery() {
  const num = id => parseInt($(id).value, 10) || 0;
  return {query: $("fQ").value.trim(), author: $("fAuthor").value.trim(), institution: $("fInst").value.trim(), doi: $("fDoi").value.trim(),
    year_from: num("fFrom"), year_to: num("fTo"), min_citations: num("fCit"), sort: $("fSort").value, limit: num("fLimit") || 15,
    sources: [...document.querySelectorAll(".fsrc:checked")].map(c => c.value)};
}
function notesBox(d) {
  const f = mk("div");
  (d.notes || []).forEach(n => f.append(mk("div", "sci-note", n)));
  Object.entries(d.errors || {}).forEach(([k, v]) => f.append(mk("div", "sci-note", k + " : " + v + " (les autres sources restent affichées).")));
  return f;
}
function paperCard(p, ctx) {
  const c = mk("div", "paper"), h = mk("h4"), u = safeUrl(p.url) || safeUrl(p.doi ? "https://doi.org/" + p.doi : "");
  if (u) { const a = mk("a", "", p.title || "(sans titre)"); a.href = u; a.target = "_blank"; a.rel = "noopener noreferrer"; h.append(a); } else h.textContent = p.title || "(sans titre)";
  c.append(h);
  const meta = mk("div", "meta");
  if (p.citations !== null && p.citations !== undefined) meta.append(mk("span", "badge", p.citations + " citations"));
  if (p.kind) meta.append(mk("span", "badge", p.kind));
  if (p.affil) meta.append(mk("span", "badge", p.affil === "EMINES" ? "EMINES" : "UM6P"));
  meta.append(mk("span", "badge b", p.source));
  meta.append(document.createTextNode([p.year, (p.authors || []).slice(0, 4).join(", ") + ((p.authors || []).length > 4 ? " et al." : ""), p.venue].filter(Boolean).join(" · ")));
  if ((p.institutions || []).length) meta.append(mk("div", "", "Institutions : " + p.institutions.slice(0, 3).join(" ; ")));
  c.append(meta);
  if (p.abstract) {
    const short = p.abstract.length > 340 ? p.abstract.slice(0, 340) + "… (cliquer pour lire la suite)" : p.abstract;
    const ab = mk("div", "abs", short); let open = false;
    ab.addEventListener("click", () => { open = !open; ab.textContent = open ? p.abstract : short; }); c.append(ab);
  } else c.append(mk("div", "abs", "Résumé non disponible chez la source."));
  const bt = mk("div", "pbtn");
  const sim = mk("button", "", "Articles similaires"); sim.addEventListener("click", () => similar(p, c)); bt.append(sim);
  const th = mk("button", "", "Existe-t-il une piste dans les thèses EMINES ?"); th.addEventListener("click", () => { $("thQ").value = (p.title + ". " + (p.abstract || "")).slice(0, 900); sciShow("the"); checkTheses(true); }); bt.append(th);
  const ind = mk("button", "", "h-index de l'auteur"); ind.addEventListener("click", () => {
    $("indAuthor").value = (p.authors || [])[0] || ""; sciShow("ind");
    runIndicators($("indAuthor").value, (p.institutions || [])[0] || ""); }); bt.append(ind);
  if (safeUrl(p.oa_url)) { const a = mk("a", "", "PDF libre accès"); a.href = p.oa_url; a.target = "_blank"; a.rel = "noopener noreferrer"; bt.append(a); }
  c.append(bt); return c;
}
function renderPapers(box, d, emptyMsg) {
  box.innerHTML = ""; box.append(notesBox(d));
  if (!(d.papers || []).length) { box.append(mk("div", "empty", emptyMsg || "Aucun article trouvé. Essayez moins de filtres ou un autre mot-clé (idéalement en anglais).")); return; }
  box.append(mk("div", "meta", d.papers.length + " article(s) — triés selon votre choix. Les citations viennent d'OpenAlex ou de Semantic Scholar."));
  d.papers.forEach(p => box.append(paperCard(p)));
}
async function similar(p, card) {
  let slot = card.querySelector(".simbox"); if (slot) { slot.remove(); return; }
  slot = mk("div", "simbox"); slot.style.marginTop = "10px"; slot.append(mk("div", "empty", "Recherche d'articles proches…")); card.append(slot);
  const d = await post("/api/papers/similar", {doi: p.doi, oa_id: p.oa_id, title: p.title});
  if (d.error) { slot.innerHTML = ""; slot.append(mk("div", "sci-note", d.error)); return; }
  renderPapers(slot, d, "Aucun article similaire trouvé.");
}
async function searchArt() {
  const q = artQuery(), out = $("artOut");
  if (!(q.query || q.author || q.doi || q.institution)) { toast("Saisissez au moins un sujet, un auteur, une université ou un DOI."); return; }
  if (!q.sources.length) { toast("Cochez au moins une source."); return; }
  out.innerHTML = ""; out.append(mk("div", "empty", "Recherche en cours dans " + q.sources.length + " source(s)…"));
  $("fGo").disabled = true;
  const d = await post("/api/papers/search", q); $("fGo").disabled = false;
  if (d.error) { out.innerHTML = ""; out.append(mk("div", "sci-note", d.error)); return; }
  lastPapers = d.papers || []; lastTopic = q.query || q.author || q.institution || q.doi; renderPapers(out, d);
}
$("fGo").addEventListener("click", searchArt);
["fQ", "fAuthor", "fInst", "fDoi"].forEach(id => $(id).addEventListener("keydown", e => { if (e.key === "Enter") searchArt(); }));
$("fSyn").addEventListener("click", async () => {
  if (!lastPapers.length) { toast("Lancez d'abord une recherche."); return; }
  const out = $("artOut"); let box = out.querySelector(".synbox"); if (box) box.remove();
  box = mk("div", "synbox"); box.append(mk("div", "empty", "Rédaction de la synthèse (cela peut prendre une à deux minutes avec Llama 3.2 3B sur l'ordinateur)…")); out.prepend(box);
  const d = await post("/api/papers/synthesis", {topic: lastTopic, papers: lastPapers.slice(0, 8)});
  box.innerHTML = ""; if (d.error) box.append(mk("div", "sci-note", d.error)); else { box.append(mk("h4", "", "Synthèse de ces articles")); box.append(mdLite(d.text)); }
});
$("fWatch").addEventListener("click", async () => {
  const d = await post("/api/veille/add", artQuery());
  if (d.error) toast(d.error); else { toast("Sujet suivi : retrouvez-le dans l'onglet Veille."); }
});

/* thèses EMINES */
async function loadTheses(quiet) {
  const d = await get("/api/theses"); if (d._status !== 200) return;
  const st = $("thStatus"); st.innerHTML = "";
  st.append(mk("div", "", d.count + " thèse(s) lue(s) — " + d.chunks + " passages indexés." + (d.files.length === 0 ? " Ajoutez les thèses EMINES (PDF) pour pouvoir vérifier si une piste existe déjà." : "")));
  if (d.running) {
    st.append(mk("div", "", "Lecture en cours : " + d.done + " / " + d.total + (d.current ? " — " + d.current : "") + " (les thèses scannées demandent plus de temps ; vous pouvez continuer à utiliser l'agent)."));
    const bar = mk("div", "sci-prog"), i = mk("i"); i.style.width = (d.total ? Math.round(100 * d.done / d.total) : 5) + "%"; bar.append(i); st.append(bar);
  }
  const box = $("thFiles"); box.innerHTML = "";
  d.files.forEach(f => {
    const r = mk("div", "row"), nm = mk("div", "nm"); nm.append(mk("b", "", f.title && f.title !== f.name ? f.title : f.name));
    nm.append(mk("small", "", f.name + (f.indexed ? " · " + f.chunks + " passages" : f.error ? " · erreur : " + f.error : " · en attente de lecture")));
    r.append(nm); const b = mk("button", "dng", "Retirer"); b.addEventListener("click", async () => { if (confirm("Retirer cette thèse de l'index ?")) { await post("/api/theses/delete", {name: f.name}); loadTheses(); } });
    r.append(b); box.append(r);
  });
}
$("thAdd").addEventListener("click", () => {
  const inp = document.createElement("input"); inp.type = "file"; inp.accept = ".pdf,application/pdf"; inp.multiple = true;
  inp.onchange = async () => {
    for (const f of inp.files) {
      toast("Envoi de " + f.name + "…");
      const r = await fetch("/api/theses/upload", {method: "POST", headers: {"X-Filename": encodeURIComponent(f.name)}, body: f});
      if (!r.ok) { let e = {}; try { e = await r.json(); } catch (x) {} toast((e.error || "Envoi impossible") + " (" + f.name + ")"); }
    }
    loadTheses();
  };
  inp.click();
});
$("thRe").addEventListener("click", async () => { await post("/api/theses/reindex"); loadTheses(); });
function hitsView(hits) {
  const f = mk("div");
  hits.forEach(h => {
    const c = mk("div", "paper"); c.append(mk("h4", "", h.title || h.name)); c.append(mk("div", "meta", "Fichier : " + h.name + " · proximité " + h.score));
    h.passages.slice(0, 2).forEach(p => c.append(mk("div", "pass", p.text.length > 700 ? p.text.slice(0, 700) + "…" : p.text)));
    f.append(c);
  });
  return f;
}
async function loadSources() {
  const d = await get("/api/sources"); if (d._status !== 200) return;
  [["scopus", "Scopus", "Elsevier (ScienceDirect / Scopus)"], ["springer", "Springer", "Springer Nature"]].forEach(([k, id, label]) => {
    $("src" + id).disabled = !d[k]; if (!d[k]) $("src" + id).checked = false;
    $("k" + id + "Tag").textContent = d[k] ? "(clé enregistrée)" : "(clé requise)";
  });
  $("kStatus").textContent = "Elsevier : " + (d.scopus ? "clé enregistrée (" + d.scopus + ")" : "pas de clé") + " · Springer : " + (d.springer ? "clé enregistrée (" + d.springer + ")" : "pas de clé");
}
async function saveKey(name, inputId) {
  const d = await post("/api/sources/keys", {name, key: $(inputId).value});
  if (d.error) { toast(d.error); return; }
  $(inputId).value = ""; toast("Clé enregistrée."); loadSources();
}
$("kScopusSave").addEventListener("click", () => saveKey("scopus", "kScopus"));
$("kSpringerSave").addEventListener("click", () => saveKey("springer", "kSpringer"));
function leadView(d, out) {
  out.innerHTML = "";
  if (d.error) { out.append(mk("div", "sci-note", d.error)); return; }
  if (d.verdict) out.append(mdLite(d.verdict));
  if (d.sources && d.sources.length) out.append(mk("div", "meta", "Sources consultées : " + d.sources.join(", ") + (d.indexed ? " + " + d.indexed + " thèse(s) locale(s)" : "")));
  Object.entries(d.errors || {}).forEach(([k, v]) => out.append(mk("div", "sci-note", k + " : " + v + " (les autres sources restent consultées).")));
  if ((d.docs || []).length) { out.append(mk("h4", "", "Travaux EMINES / UM6P les plus proches")); d.docs.forEach(p => out.append(paperCard(p))); }
  if ((d.hits || []).length) { out.append(mk("h4", "", "Thèses locales les plus proches")); out.append(hitsView(d.hits)); }
}
async function checkTheses(withVerdict, fileId) {
  const q = $("thQ").value.trim(), out = $("thOut");
  if (!q && !fileId) { toast("Décrivez d'abord la piste à vérifier."); return; }
  out.innerHTML = ""; out.append(mk("div", "empty", withVerdict ? "Recherche dans les bases scientifiques (OpenAlex, HAL…) puis rédaction du verdict : comptez de quelques secondes à quelques minutes selon le moteur d'IA…" : "Recherche des passages…"));
  if (withVerdict) { $("thGo").disabled = true; $("thPdf").disabled = true; }
  const d = await post(withVerdict ? "/api/theses/check" : "/api/theses/search", {query: q, file: fileId || ""});
  $("thGo").disabled = false; $("thPdf").disabled = false;
  if (withVerdict) { leadView(d, out); return; }
  out.innerHTML = "";
  if (d.error) { out.append(mk("div", "sci-note", d.error)); return; }
  if (!(d.hits || []).length) out.append(mk("div", "empty", "Aucun passage trouvé dans les thèses locales."));
  else { out.append(mk("h4", "", "Passages des thèses les plus proches")); out.append(hitsView(d.hits)); }
}
$("thPdf").addEventListener("click", () => {
  const inp = document.createElement("input"); inp.type = "file"; inp.accept = ".pdf,application/pdf";
  inp.onchange = async () => {
    const f = inp.files[0]; if (!f) return; toast("Lecture de " + f.name + "…");
    const r = await fetch("/api/upload", {method: "POST", headers: {"X-Filename": encodeURIComponent(f.name)}, body: f});
    let d = {}; try { d = await r.json(); } catch (e) {}
    if (!r.ok || !d.id) { toast(d.error || "Envoi impossible."); return; }
    checkTheses(true, d.id);
  };
  inp.click();
});
$("thGo").addEventListener("click", () => checkTheses(true));
$("thFind").addEventListener("click", () => checkTheses(false));

/* veille */
async function loadVeille() {
  const d = await get("/api/veille"), box = $("veiList"); box.innerHTML = "";
  $("veiHelp").classList.toggle("hidden", !!(d.topics || []).length);
  (d.topics || []).forEach(t => {
    const r = mk("div", "row"), nm = mk("div", "nm"); nm.append(mk("b", "", t.name));
    nm.append(mk("small", "", t.last_check ? "Dernière vérification : " + new Date(t.last_check * 1000).toLocaleDateString("fr-FR") : "Jamais vérifié"));
    r.append(nm);
    const b = mk("button", "", "Voir les nouveautés"); b.addEventListener("click", async () => {
      const out = $("veiOut"); out.innerHTML = ""; out.append(mk("div", "empty", "Recherche des nouveaux articles…"));
      const x = await post("/api/veille/check", {id: t.id});
      if (x.error) { out.innerHTML = ""; out.append(mk("div", "sci-note", x.error)); return; }
      renderPapers(out, x, "Rien de nouveau depuis la dernière vérification.");
      if (x.first && (x.papers || []).length) out.prepend(mk("div", "sci-note", "Première vérification : voici les articles les plus récents. La prochaine fois, seuls les nouveaux apparaîtront."));
      loadVeille();
    });
    const del = mk("button", "dng", "Ne plus suivre"); del.addEventListener("click", async () => { await post("/api/veille/delete", {id: t.id}); loadVeille(); });
    r.append(b, del); box.append(r);
  });
}

document.querySelectorAll(".tool[data-task]").forEach(c => c.addEventListener("click", () => startTask(c.dataset.task)));
function startTask(k) {
  if (guard()) return;
  conv.mode = null; renderAll();
  const n = files.filter(isPdf).length;
  if (k === "comparaison") {
    if (n >= 2) return runTask(k, LABEL[k]);
    pending = k; setHint("Choisissez au moins 2 PDF à comparer (sélection multiple possible)."); $("fileInput").click(); return;
  }
  if (n) return runTask(k, LABEL[k]);
  pending = k; setHint("Choisissez le PDF à analyser."); $("fileInput").click();
}
function card(k) {
  if (guard()) return;
  if (k === "resume") return startTask("resume");
  conv.mode = k; renderAll();
  if (k === "donnees") {
    if (files.some(f => f.kind === "data")) { setHint(""); return sendText("Analyse ces données : décris leur structure, les points d'attention et propose les analyses les plus utiles."); }
    pending = "donnees"; setHint("Choisissez un fichier CSV ou Excel à analyser (ou posez une question générale)."); $("fileInput").click(); return;
  }
  setHint(""); $("promptInput").focus();
}

/* ================= pièces jointes ================= */
let libOnly = false;
$("attachBtn").addEventListener("click", () => { libOnly = false; $("fileInput").click(); });
$("fileInput").addEventListener("change", () => { const only = libOnly; libOnly = false; addFiles($("fileInput").files, only); $("fileInput").value = ""; });
["dragenter", "dragover"].forEach(ev => $("main").addEventListener(ev, e => { e.preventDefault(); $("main").classList.add("drag"); }));
["dragleave", "drop"].forEach(ev => $("main").addEventListener(ev, e => { e.preventDefault(); if (ev === "drop" || e.target === $("main")) $("main").classList.remove("drag"); }));
$("main").addEventListener("drop", e => { libOnly = false; addFiles(e.dataTransfer.files, false); });
async function addFiles(list, onlyLibrary) {
  list = Array.from(list);  // copie : le navigateur vide la liste d'origine juste après
  const act = pending; pending = null; const added = [];
  for (const f of list) {
    if (!/\.(pdf|csv|tsv|xlsx|xls)$/i.test(f.name)) { setHint("« " + f.name + " » : formats acceptés : PDF, CSV, Excel."); continue; }
    if (!onlyLibrary && files.length >= MAX) { setHint("Maximum " + MAX + " documents par conversation."); break; }
    if (!onlyLibrary && files.some(x => x.name === f.name && x.size === f.size)) continue;
    setHint("Envoi de « " + f.name + " »...");
    const r = await fetch("/api/upload", {method: "POST", headers: {"X-Filename": encodeURIComponent(f.name), "Content-Type": /\.pdf$/i.test(f.name) ? "application/pdf" : "application/octet-stream"}, body: f});
    let d = {}; try { d = await r.json(); } catch (e) {}
    if (r.status === 401) { location.reload(); return; }
    if (!r.ok) { setHint(d.error || "Échec de l'envoi."); continue; }
    setHint("");
    if (onlyLibrary) { toast("« " + d.name + " » ajouté à la bibliothèque."); continue; }
    if (!files.some(x => x.id === d.id)) files.push({id: d.id, name: d.name, size: f.size, kind: d.kind, fresh: true});
    added.push(d); renderAttached();
  }
  if (onlyLibrary) return loadLib();
  if (act === "comparaison") {
    if (files.filter(isPdf).length >= 2) runTask("comparaison", LABEL.comparaison);
    else { pending = "comparaison"; setHint("Un seul PDF reçu : ajoutez-en au moins un autre pour comparer."); }
  }
  else if (TASKS[act] && added.some(d => d.kind === "pdf")) runTask(act, LABEL[act]);
  else if (act === "donnees" && added.some(d => d.kind === "data")) { conv.mode = "donnees"; sendText("Analyse ces données : décris leur structure, les points d'attention et propose les analyses les plus utiles."); }
}

/* ================= envoi ================= */
const LOST = "La connexion avec le programme est perdue. Vérifiez que la fenêtre noire (Lancer.bat) est toujours ouverte, puis réessayez.";
function detect(t) {
  const n = norm(t);
  const docRef = /document|article|these|pdf|papier|fichier|memoire|texte|etude|rapport/.test(n);
  let k = null;
  if (/compar|difference|similitude|\bversus\b|\bvs\b|confronte|mets? en parallele/.test(n)) k = "comparaison";
  else if (/litterature|etat de l.art|state of the art|bibliograph|travaux (connexes|relies|existants|anterieurs)/.test(n)) k = "litterature";
  else if (/\brevue\b|evalu|critique|relecture|relis|peer.?review|\breview\b|forces et faiblesses|apprecie|juge la qualite/.test(n)) k = "revue";
  else if (/analys|examin|audit/.test(n) && (docRef || n.split(/\s+/).length <= 4)) k = "revue";
  else if (/resum|synthe|summar|abstract|en bref|l.essentiel|tl;?dr|idee principale|de quoi (parle|traite)|que dit/.test(n)) k = "resume";
  if (k && k !== "comparaison" && (t.length > 110 || /chapitre|partie|section|page |phrase|lignes|mots|paragraphe|introduction|conclusion|figure|tableau|equation/.test(n))) k = null;
  return k;
}
function pickByText(text, pool) {  // « fais la revue du deuxième document », « résume article_x »
  const n = norm(text);
  const byName = pool.filter(f => { const b = norm(f.name.replace(/\.[^.]+$/, "")); return b.length >= 4 && n.includes(b); });
  if (byName.length) return byName;
  const ord = [[/\b(premier|premiere|1er|1ere|first)\b/, 0], [/\b(deuxieme|second|seconde|2e|2eme)\b/, 1], [/\b(troisieme|3e|3eme)\b/, 2], [/\b(dernier|derniere|last)\b/, pool.length - 1]];
  for (const [re, i] of ord) if (re.test(n) && pool[i]) return [pool[i]];
  return null;
}
async function autoAttach(text) {  // « résume article_supply_chain » : retrouve le document dans la Bibliothèque
  const n = norm(text);
  let d = libData; try { const r = await get("/api/library"); if (r._status === 200) d = libData = r; } catch (e) {}
  let added = 0;
  d.docs.forEach(x => { const b = norm(x.name.replace(/\.[^.]+$/, "")); if (b.length >= 4 && n.includes(b) && !files.some(f => f.id === x.id) && files.length < MAX) { files.push({id: x.id, name: x.name, size: x.size, kind: x.kind, fresh: true}); added++; } });
  if (added) renderAttached();
  return added;
}
function snapshot(c) { return {id: c.id, title: c.title, mode: c.mode || null, messages: JSON.parse(JSON.stringify(c.messages))}; }
const NEW_TITLE = "Nouvelle discussion";
const T_KINDS = [[/compar/, "Comparaison de thèses"], [/revue de litt|[ée]tat de l.art/, "Revue de littérature"], [/revue/, "Revue scientifique"], [/r[ée]sum/, "Résumé"],
  [/h[\s-]?index|facteur d.impact|impact factor|quartile|sjr/, "Indicateurs bibliométriques"], [/article|publication/, "Articles scientifiques"]];
const T_STOP = new Set("le la les un une des de du et ou au aux en dans sur pour par avec sans ce cet cette ces mon ma mes son sa ses notre votre leur je tu il elle on nous vous me moi qui que quoi est sont fait fais faire donne donner peux peut stp svp merci bonjour quel quelle quels quelles comment pourquoi combien pas plus tres tout tous document documents pdf fichier these theses revue resume article articles comparer compare explique cherche trouve montre parle deux h-index".split(" "));
function provTitle(c) {
  const u = c.messages.find(m => m.role === "user"); if (!u) return NEW_TITLE;
  const low = String(u.content).toLowerCase(), k = (T_KINDS.find(([re]) => re.test(low)) || [])[1] || "";
  const words = []; (low.match(/[\wÀ-ÿ'’-]+/g) || []).forEach(w => { w = w.replace(/^['’-]+|['’-]+$/g, ""); const f = w.normalize("NFD").replace(/[\u0300-\u036f]/g, ""); if (w.length >= 4 && !T_STOP.has(f) && !words.includes(w)) words.push(w); });
  const topic = words.slice(0, 3).join(" ");
  const t = k && topic ? k + " : " + topic : (k || (topic ? topic[0].toUpperCase() + topic.slice(1) : NEW_TITLE));
  return t.slice(0, 60);
}
function save(c) {
  if (!c.title) c.title = provTitle(c);
  const snap = snapshot(c); post("/api/conv/save", snap);
  convs = convs.filter(k => k.id !== c.id); convs.unshift(snap); renderHist();
}
function waitText(c) { const t = Math.round((Date.now() - (c.waitStart || Date.now())) / 1000); return c.wait + "\n⏱ " + Math.floor(t / 60) + " min " + String(t % 60).padStart(2, "0") + " s"; }
setInterval(() => { if (conv && conv.wait) { const w = document.querySelector("#msgList .bub.wait .wt"); if (w) w.textContent = waitText(conv); } }, 1000);
function setWait(c, text) { if (!c.wait) c.waitStart = Date.now(); c.wait = text; live[c.id] = c; if (conv === c) { renderMessages(); renderAttached(); updateSend(); renderHist(); } }
async function retitle(c) {
  if (c.titleBusy || Object.keys(live).length) return;
  const ok = c.messages.filter(m => !m.err), exch = Math.floor(ok.length / 2), first = (ok.find(m => m.role === "user") || {}).content || "";
  if (!ok.some(m => m.role === "assistant")) return;
  const stale = !c.title || c.title === NEW_TITLE || c.title === provTitle(c) || c.title === first.replace(/\s+/g, " ").slice(0, 40);
  if (!stale && ![3, 6, 10].includes(exch)) return;
  c.titleBusy = true;
  try {
    const d = await post("/api/conv/title", {messages: ok.slice(-8).map(m => ({role: m.role, content: String(m.content).slice(0, 600), files: m.files || []}))});
    if (d && d.title) { c.title = d.title; post("/api/conv/save", snapshot(c)); convs = convs.map(k => k.id === c.id ? snapshot(c) : k); renderHist(); }
  } catch (e) {}
  c.titleBusy = false;
}
function endTurn(c) {
  c.wait = null; c.cancelable = false; delete live[c.id]; save(c); retitle(c);
  if (conv === c) renderAll(); else { renderHist(); toast("Analyse terminée dans « " + c.title + " » : cliquez dessus dans la liste pour la lire."); }
}
$("promptForm").addEventListener("submit", e => { e.preventDefault(); sendText($("promptInput").value); });
function clearInput() { $("promptInput").value = ""; updateSend(); }
function say(userText, botText) {
  const c = conv; c.messages.push({role: "user", content: userText}, {role: "assistant", content: botText, err: true}); clearInput(); save(c); renderAll();
}
function consumeInput(c, text) {
  const names = files.filter(f => f.fresh).map(f => f.name); files.forEach(f => f.fresh = false);
  c.messages.push(names.length ? {role: "user", content: text, files: names} : {role: "user", content: text});
  clearInput(); $("home").classList.add("hidden");
}

async function sendText(raw) {
  const text = (raw || "").trim(); if (!text) return; if (guard()) return;
  if (!conv.mode && !files.length && detect(text)) await autoAttach(text);
  const pdfs = files.filter(isPdf);
  const k = conv.mode ? null : detect(text);
  if (k === "comparaison" && pdfs.length < 2) {
    if (!files.length && /these|pdf|document|article|fichier|memoire/.test(norm(text))) return say(text, "Pour comparer, joignez au moins 2 PDF avec le trombone, puis écrivez « compare ces documents ».");
    return chatQA(text);
  }
  if (k && pdfs.length) return runTask(k, text);
  if (k && !files.length && /these|pdf|document|article|fichier|memoire|ce texte/.test(norm(text))) return say(text, "Joignez d'abord votre document PDF avec le trombone (à gauche de la barre), puis redemandez-moi.");
  chatQA(text);
}

function releaseFiles(c, used) {   // les fichiers envoyés quittent la barre dès que le résultat est donné (ils restent ouvrables depuis la discussion et la Bibliothèque)
  if (!used.length) return;
  c.docs = used.map(f => ({id: f.id, name: f.name, size: f.size, kind: f.kind}));
  const gone = new Set(used.map(f => f.id));
  if (conv === c) files = files.filter(f => !gone.has(f.id)); else if (attachedMap[c.id]) attachedMap[c.id] = attachedMap[c.id].filter(f => !gone.has(f.id));
}
async function chatQA(text) {
  const c = conv, sent = files.slice(), unread = files.some(f => !readIds.has(f.id));
  let prior = c.docs; if (!prior) { const lm = [...c.messages].reverse().find(m => m.files && m.files.length); prior = lm ? lm.files.map(n => libData.docs.find(x => x.name === n)).filter(Boolean) : []; }
  const ids = sent.length ? sent.map(f => f.id) : prior.map(f => f.id);   // question de suivi : on garde les documents de la discussion
  consumeInput(c, text); setHint("");
  c.cancelable = true; c.cancelKind = "chat";
  setWait(c, unread ? "Lecture des documents en cours (un scan peut prendre quelques minutes)..." : "U-Research réfléchit..."); save(c); renderAttached();
  let d;
  try { d = await post("/api/chat", {messages: c.messages.filter(m => !m.err).map(m => ({role: m.role, content: m.content})), files: ids, mode: c.mode, conv: c.id}); }
  catch (e) { d = {error: LOST}; }
  if (d._status === 401) { location.reload(); return; }
  if (d.reply) { ids.forEach(i => readIds.add(i)); c.messages.push({role: "assistant", content: d.reply}); releaseFiles(c, sent); }
  else { c.messages.push({role: "assistant", content: d.error || "Une erreur est survenue.", err: true}); if (d.needs_key && conv === c) openSettings(); }
  endTurn(c);
}

async function runTask(kind, text) {
  if (guard()) return;
  const pool = files.filter(isPdf);
  const used = kind === "comparaison" ? pool : (pickByText(text, pool) || (pool.some(f => f.fresh) ? pool.filter(f => f.fresh) : pool));
  if (kind === "comparaison" && (used.length < 2 || used.length > MAX)) return say(text, "Pour comparer, joignez entre 2 et " + MAX + " PDF.");
  if (!used.length) return say(text, "Joignez d'abord un document PDF.");
  const c = conv; setHint("");
  c.messages.push({role: "user", content: text, files: used.map(f => f.name)}); files.forEach(f => f.fresh = false);
  clearInput(); $("home").classList.add("hidden");
  const full = $("fullChk").checked || /complet|detaill|integral|exhaustif|en entier/.test(norm(text));
  const head = full ? "Analyse complète en cours : cela peut prendre longtemps (10 minutes ou plus sur un PC)..."
    : (engine === "local" ? "Analyse rapide en cours sur votre PC (comptez environ 3 à 8 minutes)..." : "Analyse rapide en cours (moins de 2 minutes)...");
  c.cancelable = true; c.cancelKind = "job";
  setWait(c, head + "\nVous pouvez ouvrir un autre chat pendant ce temps."); save(c); renderAttached();
  let r;
  try { r = await post("/api/run", {task: kind, files: used.map(f => f.id), full}); } catch (e) { r = {error: LOST}; }
  if (r.error) {
    c.messages.push({role: "assistant", content: r._status === 409 ? "Une autre analyse est déjà en cours (dans une autre conversation). Attendez qu'elle se termine, puis relancez." : r.error, err: true});
    if (r.needs_key && conv === c) openSettings(); return endTurn(c);
  }
  let fails = 0;
  for (;;) {
    await new Promise(res => setTimeout(res, 1500));
    let s;
    try { s = await get("/api/status"); fails = 0; } catch (e) { if (++fails < 8) continue; c.messages.push({role: "assistant", content: LOST, err: true}); return endTurn(c); }
    if (s._status === 401) { location.reload(); return; }
    const lines = s.log || [];
    if (s.state === "running") { setWait(c, head + "\n" + lines.slice(-3).join("\n")); continue; }
    if (s.state === "done") { used.forEach(f => readIds.add(f.id)); c.messages.push({role: "assistant", content: s.result, filename: s.filename}); releaseFiles(c, used); }
    else c.messages.push({role: "assistant", content: s.error || "Une erreur est survenue.", err: true});
    return endTurn(c);
  }
}

startApp();
</script>
</body>
</html>
"""

# --------------------------------------------------------------------------
# Ressources de l'interface (images et vidéo de votre dossier U-Research-Login, déjà intégrées au fichier)
# --------------------------------------------------------------------------
ASSETS = {
    "pergola.jpg": ("image/jpeg", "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"),
    "logo_emines.png": ("image/png", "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"),
    "logo_um6p.png": ("image/png", "iVBORw0KGgoAAAANSUhEUgAAAnIAAAGKCAYAAACIB6x8AABo40lEQVR42u3dd3gc1dUG8PfM7KrLvZsOoRgIxWBJMyuLZjAQCAkxJBAIvSeQ0JLQQhISSD5qKKGHEAhgCB0MBoKs3ZFsY0I1vRn3bnXtzsz5/tiVNVrL1u5KtmX7/T2Pn0TLTtk77cwt5wJEREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREfYKwCDYdHx62W6VhyA2q6rM0NvCFImIoEB3z8uzLuvvu7IljrhPBgTxOG+dQqeKa3V/56LV1femTQ8eM8wy9GYCyyDbCtaSYMWbK7Iu6vZYOH/NXAWxeSxvnUI2Z8pHNYuj7QiyCTYdhGMMArRBh/L2R3nqaMntQYS8APE4b6zqBjujuO66hQwwRi6W1sWQWmAmwD68lou7uebTJ8OF7LIWNqi3Dh1Qbi2pjXifqdnvjU4PX0satlWvt3WuOiIEcERERETGQIyIiIiIGckRERETEQI6IiIiIgRwRERERMZAjIiIiIgZyRERERAzkiIiIiIiBHBERERExkCMiIiIiBnJEREREDOSIiIiIiIEcERERETGQIyIiItpShFgERH2UavbLiHD/idbnOdpTPMeJgRytD35LE+D7ADK9ySggAqOwCJD1ULErAm1rhSbi2e0TAMkvhITDG+cm3VvPF98DXHf1b8qgwKCqMMJhwDA3/v4n4qnyz3z/IQIJ5/FiXNcxjmd7TQSvVyN1vTKQ6HSeQjfwNhNQBcQwANOAhMIQk49iYiBHPXgjlVAYgyedAbPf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67VVma7b87w3DcOwDMPwVVXi8cTsbPevubl5p2CfMhFMicVivTK5+fTp0xcBOMmyrD+KSDmArVO1cHER/RzAW44Tm4NuphUDcFZVVdXViYR3iIjuD2BHVQxI7XECwJzkxPfefx3HeQs59+WqnQngRxUVFbuKGAcnjxV2BJCaAQLLAflYRGvD4dAb1dXVKzM4B1eI+BN9389TVQmFQktzzFP4Uvu5rKried6nXQeY3i9EjAGpY9kyderUlhym1loeDocPU9WwqoqIzFtLLdl/RPSd5Llo+KWlJbMzbGb9EMBPLcvaUUQOVsU+qrqTSHLEtKqsAvCJiNbG4/HXe3/ENhFt0VU6LALanNh25C4A5wQCucOj0egUlgwREYFNq0R9V3l5+WhVPR4dNSxvt7S0vM6SISIisGmVqK9n3Q+dKIKBwZQj6WkgiIiIWCNH1MdUVVUVAHo6OmrjFoZCocdZMkRExECOqI9zXffozglt5aFMOu8TERExkCPayFQlOIdpSyhk3M9SISIiBnJEfVwkEikTwfhATrQXUmk+iIiIGMgRoU/XxuklwXPZMHAHS4WIiMBRq0To6ylHBqlKMaCx1LRKn8Zi0RqWDBEREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREREdEG8/+fRCDCXpZ7zgAAAABJRU5ErkJggg=="),
    "intro.mp4": ("video/mp4", "AAAAIGZ0eXBpc29tAAACAGlzb21pc28yYXZjMW1wNDEAAApGbW9vdgAAAGxtdmhkAAAAAAAAAAAAAAAAAAAD6AAAE8sAAQAAAQAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgAACXB0cmFrAAAAXHRraGQAAAADAAAAAAAAAAAAAAABAAAAAAAAE8sAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAABAAAAABQAAAALQAAAAAAAkZWR0cwAAABxlbHN0AAAAAAAAAAEAABPLAAAEAAABAAAAAAjobWRpYQAAACBtZGhkAAAAAAAAAAAAAAAAAAA8AAABMABVxAAAAAAALWhkbHIAAAAAAAAAAHZpZGUAAAAAAAAAAAAAAABWaWRlb0hhbmRsZXIAAAAIk21pbmYAAAAUdm1oZAAAAAEAAAAAAAAAAAAAACRkaW5mAAAAHGRyZWYAAAAAAAAAAQAAAAx1cmwgAAAAAQAACFNzdGJsAAAAw3N0c2QAAAAAAAAAAQAAALNhdmMxAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAABQAC0ABIAAAASAAAAAAAAAABFUxhdmM2MC4zMS4xMDIgbGlieDI2NAAAAAAAAAAAAAAAGP//AAAANmF2Y0MBZAAf/+EAG2dkAB+s2UBQBbpqCgwMgAAAAwCAAAAeB4wYywEABGjvjcv9+PgAAAAAE2NvbHJuY2x4AAUABgAGAAAAABRidHJ0AAAAAAABFrUAARa1AAAAGHN0dHMAAAAAAAAAAQAAAJgAAAIAAAAAFHN0c3MAAAAAAAAAAQAAAAEAAAS4Y3R0cwAAAAAAAACVAAAAAQAABAAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAEAAAAAAEAAAgAAAAAAgAAAgAAAAABAAAEAAAAAAEAAAYAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACAAAAAACAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAABgAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoAAAAAAQAABAAAAAABAAAAAAAAAAEAAAIAAAAAAQAACgAAAAABAAAEAAAAAAEAAAAAAAAAAQAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAgAAAAAAgAAAgAAAAABAAAKAAAAAAEAAAQAAAAAAQAAAAAAAAABAAACAAAAAAEAAAoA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"),
}

# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Résumé / revue scientifique / revue de littérature de thèse (Llama 3.2 3B).")
    parser.add_argument("pdf", nargs="?", help="chemin du PDF (sinon une fenêtre s'ouvre)")
    parser.add_argument("--resume", action="store_true", help="faire le résumé (fonctionnalité 1)")
    parser.add_argument("--revue", action="store_true", help="faire la revue scientifique (fonctionnalité 2)")
    parser.add_argument("--litterature", action="store_true", help="faire la revue de littérature (fonctionnalité 3)")
    parser.add_argument("--comparer", nargs="+", metavar="PDF", help="comparer plusieurs thèses (fonctionnalité 4)")
    parser.add_argument("--complet", action="store_true", help="lire la thèse en entier (beaucoup plus long)")
    parser.add_argument("--fenetres", action="store_true", help="utiliser de petites fenêtres au lieu de l'interface web")
    parser.add_argument("--db", metavar="ID", help="identifiant d'une thèse de la base EMINES")
    args = parser.parse_args()

    FULL_MODE = args.complet
    # Sans option : on ouvre l'interface U-Research dans le navigateur
    if not (args.pdf or args.db or args.resume or args.revue or args.litterature or args.comparer
            or args.fenetres):
        run_web_interface()
        raise SystemExit(0)

    try:
        api_key = get_api_key()  # demandée en premier si elle n'est pas encore enregistrée
    except RuntimeError as e:
        sys.exit(f"Erreur : {e}")
    print(f"Moteur utilisé : {describe_key(api_key)}")

    task_name = ("comparaison" if args.comparer else "litterature" if args.litterature
                 else "revue" if args.revue else "resume" if args.resume else choose_task())
    if task_name not in TASKS:
        sys.exit("Aucun choix effectué.")
    task = TASKS[task_name]

    if task_name == "comparaison":  # plusieurs PDF : traité à part
        paths = args.comparer or choose_pdf_files()
        try:
            result = compare_theses(paths)
        except (ValueError, RuntimeError, NotImplementedError, OSError) as e:
            sys.exit(f"Erreur : {e}")
        print("\n" + "=" * 60 + "\n" + task["title"] + "\n" + "=" * 60 + "\n")
        print(result)
        names = "_".join(os.path.splitext(os.path.basename(p))[0][:20] for p in paths[:3])
        out_path = os.path.join(os.path.dirname(os.path.abspath(paths[0])), "comparaison_" + names + ".txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"\nEnregistré dans : {out_path}")
        sys.exit(0)

    if not args.pdf and not args.db:
        args.pdf = choose_pdf_file()
        if not args.pdf:
            sys.exit("Aucun fichier choisi.")

    try:
        result = task["function"](pdf_path=args.pdf, thesis_id=args.db)
    except (ValueError, RuntimeError, NotImplementedError, OSError) as e:
        sys.exit(f"Erreur : {e}")

    print("\n" + "=" * 60 + "\n" + task["title"] + "\n" + "=" * 60 + "\n")
    print(result)

    if args.pdf:  # on garde aussi le résultat dans un fichier texte à côté du PDF
        out_path = os.path.splitext(args.pdf)[0] + task["suffix"]
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"\nEnregistré dans : {out_path}")
