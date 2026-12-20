"""Exercise the running app over HTTP with real inputs (gradio_client). usage: python scripts/http_smoke.py URL [raw_photo]"""
import json, sys, time
from pathlib import Path
from gradio_client import Client, handle_file
url = sys.argv[1]; S = Path(__file__).resolve().parent.parent / "samples"; ex = json.loads((S / "samples.json").read_text())
c = Client(url, verbose=False)
def run(name, fundus=None, oct_=None, eye="Auto", clin=(None,) * 9, itype="Full fundus photo"):
    t = time.perf_counter()
    try:
        out = c.predict(handle_file(str(fundus)) if fundus else None, itype, handle_file(str(oct_)) if oct_ else None, eye, *clin, api_name="/predict")
        raw = out[4]; print(f"{name:34s} p={raw['probability']:.3f} {raw['label']:22s} branches={'+'.join(raw['branches_used'])} "
                           f"{time.perf_counter()-t:5.1f}s device={raw['device']} warn={len(raw['warnings'])}")
        return raw
    except Exception as e:
        print(f"{name:34s} ERROR -> {type(e).__name__}: {str(e)[:110]}"); return None
fg, fn, og, on = ex[0], ex[1], ex[2], ex[3]
print(c.predict(api_name="/status"))
run("fundus glaucoma (PAPILA)", S / fg["fundus"], eye=fg["eye"])
run("fundus normal (PAPILA)", S / fn["fundus"], eye=fn["eye"])
run("fundus glaucoma + clinical", S / fg["fundus"], eye=fg["eye"], clin=fg["clinical"])
run("clinical only (normal row)", clin=fn["clinical"])
run("OCT POAG (Maetschke)", oct_=S / og["oct"], eye=og["eye"])
run("OCT normal (Maetschke)", oct_=S / on["oct"], eye=on["eye"])
run("fundus + OCT (untested combo)", S / fg["fundus"], oct_=S / og["oct"])
if len(sys.argv) > 2: run("raw camera photo (autocrop)", sys.argv[2])
run("disc-crop option on normal", S / fn["fundus"], itype="Optic-disc crop")
run("empty request (expect error)")
run("text file as OCT (expect error)", oct_=Path(__file__))
