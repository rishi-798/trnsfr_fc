"""Fetch freely licensed player photos from Wikimedia Commons, with credits.

Each player's Transfermarkt ID is looked up on Wikidata (property P2446) to find their
photo (P18). Commons then gives the author and licence; only photos under CC BY, CC BY-SA,
CC0 or public domain are kept. Each photo is cropped to a square around the face and saved as
site/img/players/<id>.jpg, and its
credit goes to data/photos.json. export_site_data.py attaches the credit to each player, and
the site shows it under the photo.

Players already in data/photos.json are skipped, so rerunning only fetches new players.

Faces are found with OpenCV's YuNet detector (pip install "opencv-python-headless==4.10.0.84";
its small model is downloaded to data/raw/models on first use). Without OpenCV, crops take
the top of the photo. Only this script needs OpenCV and Pillow; the site export doesn't.

Usage:
  python scripts/player_photos.py            # fetch photos for players that don't have one yet
  python scripts/player_photos.py --refresh  # look everyone up again (photos change on Wikidata)
  python scripts/player_photos.py --recrop   # redo the crops from the downloaded originals
"""
import argparse
import html
import json
import re
import time
from pathlib import Path
from urllib.parse import unquote

import requests
from PIL import Image, ImageOps

try:
    import cv2
    import numpy as np
except ImportError:  # optional: without it, crops take the top of the photo
    cv2 = None

ROOT = Path(__file__).resolve().parent.parent
PLAYERS = ROOT / "site" / "data" / "players.json"
CREDITS = ROOT / "data" / "photos.json"
OUT = ROOT / "site" / "img" / "players"
CACHE = ROOT / "data" / "raw" / "photos"  # originals, gitignored with the rest of data/raw
YUNET = ROOT / "data" / "raw" / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SIZE = 256  # px square; shown at up to ~120px, so sharp on high-density screens
HEADERS = {"User-Agent": "transfer-fc-photos/1.0 (static football stats site; non-commercial)"}
# photos checked by eye that don't show the player's face; these players keep their initials
REJECT = {339556: "Rico Henry: back to the camera", 340918: "Caoimhín Kelleher: bent over, face hidden"}
# author fields that hold a paragraph instead of a name, fixed by hand from the file page
AUTHOR_FIX = {369316: "Serkan Yakın"}
FREE = re.compile(r"^(cc by(-sa)?( \d\.\d)?|cc0|public domain|pd\b)", re.I)


def fetch(method, url, tries=12, **kwargs):
    """A request that waits out rate limits (as long as Wikimedia asks), timeouts and server errors."""
    for attempt in range(tries):
        try:
            r = requests.request(method, url, headers=HEADERS, timeout=60, **kwargs)
        except (requests.ConnectionError, requests.Timeout):
            wait = min(10 * (attempt + 1), 120)
            print(f"  no response, retrying in {wait}s")
        else:
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r
            wait = int(r.headers.get("retry-after", 60))
            print(f"  {'rate limited' if r.status_code == 429 else f'server error {r.status_code}'}, waiting {wait}s")
        time.sleep(wait)
    raise RuntimeError(f"gave up on {url} after {tries} tries")


def wikidata_photos(ids):
    """Transfermarkt ID -> Commons file name, for players whose Wikidata item has a photo."""
    values = " ".join(f'"{i}"' for i in ids)
    query = f"SELECT ?tm ?img WHERE {{ VALUES ?tm {{ {values} }} ?p wdt:P2446 ?tm ; wdt:P18 ?img . }}"
    r = fetch("POST", "https://query.wikidata.org/sparql", data={"query": query, "format": "json"})
    photos = {}
    for b in r.json()["results"]["bindings"]:
        name = unquote(b["img"]["value"].rsplit("/", 1)[1])
        photos.setdefault(int(b["tm"]["value"]), name)  # a few players have several; keep the first
    return photos


def plain(text):
    """Commons metadata is HTML; credits need plain text."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def tidy_author(text):
    """Credits are often 'Name from City' wrapped in links; keep the readable part."""
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text.replace("[", " ").replace("]", " ")).strip()
    return text if len(text) <= 80 else text[:79].rsplit(" ", 1)[0] + "…"


def commons_info(files):
    """Commons file name -> download URL, author, licence and page, 50 files per request."""
    info = {}
    for start in range(0, len(files), 50):
        batch = files[start:start + 50]
        r = fetch("GET", "https://commons.wikimedia.org/w/api.php", params={
            "action": "query", "format": "json", "formatversion": 2, "prop": "imageinfo",
            "titles": "|".join(f"File:{f}" for f in batch),
            "iiprop": "url|extmetadata", "iiurlwidth": 500,  # a size wikipedia already serves (infobox photos); 960 hit rate limits fast
            "iiextmetadatafilter": "Artist|Credit|LicenseShortName|LicenseUrl",
        })
        query = r.json()["query"]
        # the API normalises titles (e.g. underscores); map them back to what Wikidata gave
        back = {n["to"]: n["from"] for n in query.get("normalized", [])}
        for page in query["pages"]:
            if "imageinfo" not in page:
                continue
            ii, meta = page["imageinfo"][0], page["imageinfo"][0].get("extmetadata", {})
            title = back.get(page["title"], page["title"])
            info[title.removeprefix("File:")] = {
                # without the ?utm_… tracking tags, so the request can be served from wikimedia's cache
                "url": (ii.get("thumburl") or ii["url"]).split("?")[0],
                "page": ii["descriptionurl"],
                "author": plain(meta.get("Artist", {}).get("value")) or plain(meta.get("Credit", {}).get("value")),
                "license": plain(meta.get("LicenseShortName", {}).get("value")),
                "license_url": meta.get("LicenseUrl", {}).get("value", ""),
            }
        time.sleep(0.5)
    return info


def download(url, path):
    path.write_bytes(fetch("GET", url).content)
    time.sleep(4)  # faster bursts get ~35 photos, then a 10-minute block


_detector = None


def largest_face(img):
    """(x, y, w, h) of the biggest face YuNet finds, or None. Its box runs forehead to chin."""
    global _detector
    if cv2 is None or not hasattr(cv2, "FaceDetectorYN"):
        return None
    if _detector is None:
        if not YUNET.exists():
            YUNET.parent.mkdir(parents=True, exist_ok=True)
            YUNET.write_bytes(requests.get(YUNET_URL, headers=HEADERS, timeout=60).content)
        _detector = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), 0.7)
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    _detector.setInputSize((bgr.shape[1], bgr.shape[0]))
    _, faces = _detector.detect(bgr)
    if faces is None:
        return None
    return max((f[:4] for f in faces), key=lambda f: f[2] * f[3])


def crop(src, dest):
    """Square head-and-shoulders crop around the largest face, or the top of the photo."""
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    w, h = img.size
    face = largest_face(img)
    if face is not None:
        fx, fy, fw, fh = (float(v) for v in face)
        # head and shoulders, but never zoomed in so far that a small face turns to mush
        side = int(min(max(max(fw, fh) * 2.4, 200), w, h))
        cx, cy = fx + fw / 2, fy + fh / 2
        left = int(min(max(cx - side / 2, 0), w - side))
        top = int(min(max(cy - side * 0.42, 0), h - side))  # face a little above centre
        how = "face"
    else:
        side = min(w, h)
        left, top = (w - side) // 2, 0
        how = "top"
    img.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.LANCZOS) \
        .save(dest, "JPEG", quality=82, optimize=True, progressive=True)
    return how


def save(credits):
    CREDITS.write_text(json.dumps(dict(sorted(credits.items(), key=lambda kv: int(kv[0]))), indent=1, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refresh", action="store_true", help="look every player up again")
    parser.add_argument("--recrop", action="store_true", help="redo crops from downloaded originals")
    args = parser.parse_args()

    credits = {} if args.refresh or not CREDITS.exists() else json.loads(CREDITS.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    if args.recrop:
        for pid, c in credits.items():
            c["crop"] = crop(CACHE / f"{pid}.jpg", OUT / f"{pid}.jpg")
    else:
        ids = sorted({p["id"] for p in json.loads(PLAYERS.read_text())["players"]})
        todo = [i for i in ids if str(i) not in credits and i not in REJECT]
        print(f"{len(ids)} players, {len(todo)} to look up")
        photos = wikidata_photos(todo)
        info = commons_info(sorted(set(photos.values())))
        skipped = []
        for pid, name in sorted(photos.items()):
            meta = info.get(name)
            if not meta or not FREE.match(meta["license"]):
                skipped.append((pid, name, meta and meta["license"]))
                continue
            original = CACHE / f"{pid}.jpg"
            if args.refresh or not original.exists():
                try:
                    download(meta["url"], original)
                except RuntimeError as e:  # one stubborn file shouldn't stop the run; rerun to retry it
                    print(f"  skipped {pid} for now: {e}")
                    continue
            credits[str(pid)] = {"file": name, "page": meta["page"], "author": meta["author"] or "unknown author",
                                 "license": meta["license"], "license_url": meta["license_url"],
                                 "crop": crop(original, OUT / f"{pid}.jpg")}
            save(credits)  # after every photo, so an interrupted run keeps what it fetched
        print(f"{len(photos)} found on Wikidata; skipped {len(skipped)} without a free licence")
        for s in skipped:
            print("  skipped", *s)

    for pid in REJECT:
        credits.pop(str(pid), None)
    for pid, c in credits.items():
        c["author"] = AUTHOR_FIX.get(int(pid)) or tidy_author(c["author"]) or "unknown author"
    # drop thumbnails for players who no longer have a credited photo
    for f in OUT.glob("*.jpg"):
        if f.stem not in credits:
            f.unlink()
    save(credits)
    faces = sum(c["crop"] == "face" for c in credits.values())
    print(f"{len(credits)} photos ({faces} cropped to a face) -> {OUT.relative_to(ROOT)}, credits -> {CREDITS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
