"""
Convierte los guiones de «Civilizaciones» (guiones/*.txt) en audio con voces neuronales
(Piper, código abierto) y prepara en dist/ lo que se publica en la release «audio»:
  - NN-nombre.ogg de cada episodio nuevo o cambiado
  - index.json con la lista que lee la app
  - manifest.json con la huella de cada guion (para no regenerar lo que no cambia)
Se ejecuta en GitHub Actions.

Mejoras de "radio":
  1. Pausas según la puntuación (más largas tras «?», «:» o punto y aparte).
  2. Dos voces: narrador (davefx) y presentadora (sharvard, voz femenina) para el título,
     los rótulos de cada parte, el cierre y el texto entre «comillas latinas».
  3. Sintonía corta original al principio y al final, y lluvia muy suave de fondo.

Uso: python tools/civ_tts.py <narrador.onnx> <presentadora.onnx> <manifest_anterior.json>
"""
import hashlib
import io
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

try:
    from piper_tts import PiperVoice, SynthesisConfig
except ImportError:  # versiones antiguas
    from piper import PiperVoice, SynthesisConfig

CIV = Path("guiones")
RAIN = Path("assets/lluvia.ogg")
DIST = Path("dist")
SR = 22050

NARRATOR = SynthesisConfig(length_scale=1.08, noise_scale=0.72, noise_w_scale=0.85, sentence_silence=0.0)
PRESENTER = SynthesisConfig(length_scale=1.05, noise_scale=0.66, noise_w_scale=0.8, sentence_silence=0.0)

# Pausa tras cada frase según cómo termina (segundos)
PAUSE = {"?": 0.65, "!": 0.55, ":": 0.55, ";": 0.45, "…": 0.6, ".": 0.4}
PARAGRAPH = 0.9
SECTION = 1.4   # antes y después de un rótulo de parte

ORDINAL = r"(Primera|Segunda|Tercera|Cuarta|Quinta|Sexta|Séptima|Octava|Novena|Décima|Undécima|Duodécima|Decimo\w+|Vigésima\w*)"
SECTION_RE = re.compile(rf"^({ORDINAL} parte\.|Epílogo\.)")


def silence(sec: float) -> np.ndarray:
    return np.zeros(int(SR * sec), dtype=np.float32)


def to_sr(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return x
    n = int(len(x) * SR / sr)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def say(voice: PiperVoice, text: str, cfg: SynthesisConfig) -> np.ndarray:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w, syn_config=cfg)
    buf.seek(0)
    with wave.open(buf, "rb") as r:
        sr = r.getframerate()
        x = np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    return to_sr(x, sr)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if s]


def speak_block(voice, cfg, text) -> list[np.ndarray]:
    out = []
    for s in sentences(text):
        out.append(say(voice, s, cfg))
        out.append(silence(PAUSE.get(s.rstrip()[-1], 0.35)))
    return out


def chime(rising: bool = True) -> np.ndarray:
    """Sintonía original: cuatro notas suaves tipo campana con cola larga."""
    notes = [220.0, 329.63, 440.0, 659.25]
    if not rising:
        notes = notes[::-1]
    total = int(SR * 5.5)
    y = np.zeros(total, dtype=np.float32)
    for i, f in enumerate(notes):
        start = int(SR * 0.45 * i)
        t = np.arange(total - start) / SR
        env = np.exp(-t * 1.1) * (1 - np.exp(-t * 60))
        tone = (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6 * np.pi * f * t)) * env
        y[start:] += tone.astype(np.float32) * 0.22
    return y


def write_wav(path: Path, x: np.ndarray) -> None:
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def load_presenter(path: str | None):
    if not path:
        return None, None
    v = PiperVoice.load(path)
    cfg = PRESENTER
    try:
        spk = json.loads(Path(path + ".json").read_text()).get("speaker_id_map", {})
        sid = spk.get("F", spk.get("f"))
        if sid is None and len(spk) > 1:
            sid = sorted(spk.values())[-1]
        if sid is not None:
            cfg = SynthesisConfig(speaker_id=sid, length_scale=PRESENTER.length_scale,
                                  noise_scale=PRESENTER.noise_scale, noise_w_scale=PRESENTER.noise_w_scale,
                                  sentence_silence=0.0)
    except Exception as e:
        print("Aviso presentadora:", e)
    return v, cfg


def render(script: Path, narrator, presenter, pcfg, out: Path) -> float:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", script.read_text(encoding="utf-8")) if p.strip()]
    parts: list[np.ndarray] = []
    for i, p in enumerate(paragraphs):
        is_title = i == 0
        is_outro = p.startswith("Esto ha sido Civilizaciones")
        is_section = bool(SECTION_RE.match(p)) and len(p) < 140
        pv, pc = (presenter, pcfg) if presenter else (narrator, NARRATOR)
        if is_title or is_section or is_outro:
            if is_section:
                parts.append(silence(SECTION - PARAGRAPH))
            parts += speak_block(pv, pc, p)
            parts.append(silence(SECTION if (is_title or is_section) else PARAGRAPH))
        else:
            # Texto entre «» con la otra voz (citas)
            for k, chunk in enumerate(re.split(r"[«»]", p)):
                if chunk.strip():
                    parts += speak_block(pv if k % 2 else narrator, pc if k % 2 else NARRATOR, chunk)
            parts.append(silence(PARAGRAPH))
        print(f"  {script.name}: párrafo {i + 1}/{len(paragraphs)}", flush=True)

    voice = np.concatenate(parts)
    head = np.concatenate([chime(True), silence(0.3)])
    tail = np.concatenate([silence(0.8), chime(False)])
    full = np.concatenate([head, voice, tail])
    wav = DIST / (script.stem + ".wav")
    write_wav(wav, full)
    dur = len(full) / SR

    if RAIN.exists():
        flt = (f"[1:a]aresample={SR},aformat=channel_layouts=mono,volume=0.07,"
               f"afade=t=in:d=6,afade=t=out:st={max(0, dur - 8):.1f}:d=8[amb];"
               f"[0:a][amb]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-18:TP=-2[a]")
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-stream_loop", "-1", "-i", str(RAIN),
               "-filter_complex", flt, "-map", "[a]"]
    else:
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-af", "loudnorm=I=-18:TP=-2"]
    cmd += ["-c:a", "libopus", "-b:a", "32k", "-application", "audio", str(out)]
    subprocess.run(cmd, check=True)
    wav.unlink()
    print(f"OK {out} ({out.stat().st_size / 1e6:.1f} MB, {dur / 60:.0f} min)")
    return dur


def fingerprint(script: Path) -> str:
    h = hashlib.sha256(script.read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def main() -> None:
    narrator_path, presenter_path, old_manifest = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    DIST.mkdir(exist_ok=True)
    manifest = json.loads(old_manifest.read_text()) if old_manifest.exists() and old_manifest.stat().st_size else {}
    episodes = json.loads(Path("episodios.json").read_text(encoding="utf-8"))

    todo = []
    for ep in episodes:
        g = ep.get("guion")
        if g and (CIV / g).exists():
            fp = fingerprint(CIV / g)
            if manifest.get(g, {}).get("fp") != fp:
                todo.append((ep, CIV / g, fp))

    if todo:
        narrator = PiperVoice.load(narrator_path)
        presenter, pcfg = load_presenter(presenter_path)
        for ep, script, fp in todo:
            out = DIST / (script.stem + ".ogg")
            dur = render(script, narrator, presenter, pcfg, out)
            manifest[script.name] = {"fp": fp, "audio": out.name, "min": round(dur / 60),
                                     "mb": round(out.stat().st_size / 1e6, 1)}
    else:
        print("Civilizaciones: no hay episodios nuevos ni cambiados")

    index = []
    for ep in episodes:
        m = manifest.get(ep.get("guion") or "", {})
        index.append({"n": ep["n"], "t": ep["t"], "audio": m.get("audio", ""), "min": m.get("min", 0), "mb": m.get("mb", 0)})
    (DIST / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    (DIST / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"index.json: {sum(1 for e in index if e['audio'])} episodios con audio de {len(index)}")


if __name__ == "__main__":
    main()
