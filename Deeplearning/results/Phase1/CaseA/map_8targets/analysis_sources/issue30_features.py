"""Read-only legacy acoustic definitions, adapted to the saved 0.20s audio."""
import ast
from pathlib import Path
import numpy as np
from scipy import signal,stats
from .issue30_data import ROOT,sha

LEGACY=ROOT.parent/'legacy/analysis'
SE_SOURCE=LEGACY/'Birdsong_complex_ver2.0.py'
HNR_SOURCE=LEGACY/'Birdsong_HNR_index.py'


def legacy_namespace():
    """Load constants/functions only; never execute old directory scans/writes."""
    import pandas as pd
    tree=ast.parse(HNR_SOURCE.read_text());nodes=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef):nodes.append(node)
        elif isinstance(node,ast.Assign) and all(isinstance(t,ast.Name) and t.id.isupper() and t.id not in ('ANALYSIS_SETS','FILENAME_PATTERN') for t in node.targets):nodes.append(node)
    scope=dict(np=np,pd=pd,correlate=signal.correlate,spectrogram=signal.spectrogram,
               welch=signal.welch,entropy=stats.entropy)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(HNR_SOURCE),'exec'),scope)
    return scope


def features(audio):
    import pandas as pd
    from .evaluation import descriptors
    y=np.asarray(audio,np.float64)
    # Legacy scripts operate on native10MHz CSVs. Preserve their24.576ms
    # windows/bins via the existing display resampling; this adds no information.
    from .acoustic_views import display_psd
    legacy=legacy_namespace();up=signal.resample(y,len(y)*200)
    df=pd.DataFrame(dict(time=np.arange(len(up))/1e7,pi=up))
    se=float(legacy['calculate_spectral_entropy'](df))
    h=legacy['calculate_sci_with_hnr_filter'](df)
    f,t,p,ref=display_psd(y);mass=p.mean(1);mask=(f>=250)&(f<=10000)
    dominant=float(f[mask][np.argmax(mass[mask])]) if np.any(mask) else None
    def finite(v):return float(v) if v is not None and np.isfinite(v) else None
    status=h['status'];candidate=finite(h.get('f_AFF(Hz)'))
    # SCI gating and F0 confidence remain explicit. Never fill an unknown F0.
    return dict(SE=se,legacy_HNR_dB=finite(h.get('HNR(dB)')),
                legacy_f_AFF_candidate_Hz=candidate,
                f0_Hz=candidate if status=='OK' else None,
                SCI=finite(h.get('SCI')),legacy_f_MSF_Hz=finite(h.get('f_MSF(Hz)')),
                legacy_status=status,f0_unavailable_reason=None if status=='OK' else status,
                PSD_dominant_Hz=dominant,
                own_peak_late_ac_ratio=float(np.std(y[-1000:])/max(float(abs(y).max()),1e-8)),
                current_auxiliary=descriptors(y,50000))


def provenance():
    return dict(SE_source=str(SE_SOURCE.relative_to(ROOT.parent)),SE_source_sha256=sha(SE_SOURCE),
                HNR_SCI_source=str(HNR_SOURCE.relative_to(ROOT.parent)),HNR_SCI_source_sha256=sha(HNR_SOURCE),
                ROI_s=[0,.2],legacy_ROI_start_s=0.,legacy_native_rate=1e7,current_audio_rate=50000,
                resampling='scipy.signal.resample,50kHz->10MHz; no added information',
                SE=dict(window='blackmanharris',nperseg=245760,noverlap=184320,band_Hz=[250,12000],
                        normalization='Shannon base2 / log2(number of band bins)',silence_gate_peak_PSD=1e5),
                HNR_SCI=dict(frame_s=.01,hop_s=.005,AC_search_Hz=[250,3500],minimum_HNR_dB=3.8,
                             minimum_active_ratio=.7,minimum_active_duration_s=.08,
                             SCI='Welch band250..12000Hz centroid / f_AFF; withheld by original status gates'),
                historical_raw_map_available=False,historical_audio_comparison='not executable: original49k MAP/audio absent',
                caution='Current0.20s filtered signals share analysis settings. Historical0.12s/raw/no-filter sources and x0/version ambiguities prevent claiming exact prior-MAP equality. SE0 can mean legacy band-power gate failure.')
