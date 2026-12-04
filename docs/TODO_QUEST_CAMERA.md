# Camera della testa nel Quest: stato e cose da fare

Obiettivo: chi guida il robot col Meta Quest 3 vede nel visore quello che vede la camera della testa dell'H2, in stereo.

Sviluppata sul branch `feature/stereo-sbs-camera`, portata il 2026-12-04 su `quest3-support` (questo repo) e su `main` (`JOiiNT-LAB/h2_isaac_env`); il branch è stato poi cancellato.

## Stato al 2026-12-04

- **Funziona col visore:** quad stereo (`QUEST_CAMERA=quad`) e panorama 360 stereo da Isaac (`QUEST_CAMERA=pano`), con la sfera compensata (il mondo resta fermo) e il percorso 4096×2048 con decodifica nvjpeg su GPU. Branch `feature/stereo-sbs-camera` unito e cancellato.
- **Aperto:** riga `[Camera]` col visore dopo il fix dello stream nvjpeg; Isaac fermo senza errori il 2026-12-03; i controlli rimandati della fase 3; le misure della fase 4; la vista A.

## Situazione di partenza

- Il processo `quest` usa la sessione OpenXR di CloudXR solo per **leggere** il visore: testa, controller, pulsanti e body tracking ([src/interface/teleop/xr/isaac_xrt.py](../src/interface/teleop/xr/isaac_xrt.py)). Non disegna niente nel visore.
- Isaac pubblica la camera della testa in stereo affiancato (SBS) su ZMQ `5570`, nel formato di [camera_feed.py](../src/interface/teleop/camera_feed.py) (`eyes=2`). Oggi lo legge solo `camera_feed view`.
- `config/h2_head_adjust.env` imposta `HEAD_CONTROL=fixed`, quindi la testa del robot non segue quella dell'operatore. Per l'immersione serve `HEAD_CONTROL=headset`, che `pico.py` supporta già.

## Come si disegna nel visore

`isaacteleop` 1.5.175, già installato in `.venv_quest`, contiene `isaacteleop.viz` (Televiz), un compositor Vulkan:

- in modalità `DisplayMode.kXr` crea **lui** la sessione OpenXR, con il binding grafico;
- disegna layer stereo `QuadLayer`, `CylinderLayer`, `EquirectLayer` e `ProjectionLayer`, a partire da array CUDA (cupy e torch sono nel venv);
- DeviceIO si aggancia alla stessa sessione con `oxr.OpenXRSessionHandles(*viz.get_oxr_handles())`.

Il modello da seguire è quello di NVIDIA in `isaacteleop/teleop_session_manager/twin_runner.py`. All'avvio: il thread di render crea la sessione, poi si apre DeviceIO, poi parte il ciclo dei frame. In chiusura l'ordine è inverso. In un container con GPU, in modalità offscreen, le chiamate all'API sono già verificate.

## Cose da fare

- [x] **Fase 0: prova col visore.** Da fare per prima: decide se il resto del piano sta in piedi. Chiudere la teleop prima di lanciarla. Da `sonic_h2_env`:
  ```bash
  ./start_simulation.sh up
  docker compose cp sonic_repo/scripts/quest_viz_probe.py sonic:/usr/local/bin/quest_viz_probe.py
  docker compose exec sonic bash -lc 'source scripts/setup_env.sh; cd /workspace/sonic_repo; \
    PYTHONPATH=src .venv_quest/bin/python /usr/local/bin/quest_viz_probe.py --use-adb'
  ```
  Con il Wi-Fi si toglie `--use-adb`. Nel visore si deve vedere un quadrato a circa 1,5 m: rosso a righe nell'occhio sinistro, blu nel destro, con una barra bianca che scorre. Nel terminale le righe `head/L/R/body` devono continuare ad aggiornarsi.
  **Se il tracking si ferma quando la sessione la crea Televiz, il piano va rivisto.**
  **Esito (2026-12-03): GO.** Con il Quest via USB si vedono il quad stereo (rosso a righe a sinistra, blu a destra) e la barra che scorre. Con la sessione creata da Televiz, testa e corpo si aggiornano. Il render va a 70-80 fps, `missed 0`.
  - Prima del probe va scaricato il client web in `/root/.cloudxr/static-client`, dalla versione `v1.6.152` come fa `teleop_terminator.sh`. Senza questo passaggio isaacteleop 1.5.175 cerca `v1.5.175` e riceve 404.
  - Gli errori `xrCreateHandTrackerEXT ... does not support hand tracking` sono normali.
  - Da verificare: durante la prova i controller sono passati a `--`, forse perché in standby.
  - Per la Fase 1: al primo Ctrl+C il thread Viz non si chiude entro 5 s. La chiusura va resa robusta.
- [x] **Fase 1: sessione condivisa in `isaac_xrt.py`.** Variabile `QUEST_CAMERA=off|quad`. Il default è `off`, cioè il percorso di oggi con `oxr.OpenXRSession`. Con `quad`, un thread di render come in `TwinRunner` possiede la `VizSession` e DeviceIO usa i suoi handle. Quando la sessione si riapre, l'ordine di chiusura resta lo stesso.
  **Esito (2026-12-03): funziona col visore.** Teleop in simulazione con `QUEST_ARGS="--isaac-camera quad"` e `scripts/camera_test_pattern.py` sulla porta 5570: si vede l'immagine di prova stereo e il robot segue (PLANNER e VR_3PT). Render a 69-74 fps, `missed 0`.
  - Da verificare: una volta il ciclo di render è rimasto fermo per circa 35 s, probabilmente perché il Quest aveva tolto il focus all'app. Il tracking non si è fermato.
  - Da verificare: col pattern fermato (Ctrl+C) il quad sparisce entro 0,5 s? La chiusura della teleop è rapida?
  - A+B+X+Y è lo stop della teleop: ferma la policy e chiude il manager. Senza banda, il robot cade. Non va usato per ricalibrare.
  - Opzioni di `pico.py`: `--isaac-camera off|quad`, più `--isaac-camera-endpoint/-distance/-size/-height`. Si passano con `QUEST_ARGS="--isaac-camera quad"`, senza toccare gli script.
  - `xr/viz_render.py` (`VizRenderThread`): thread daemon, tutte le attese hanno un timeout, `xr_system_wait_seconds=1` invece di -1. Se la sessione va in `kLost`/`kStopping`, la teleop la riapre.
  - `camera_layer`: su cambio di risoluzione usa `session.remove_layer()`.
  - `sync_sources()` in `sonic_h2_env/start_simulation.sh` ora copia anche `xr/camera_layer.py` e `xr/viz_render.py`. Committato su `main` di `sonic_h2_env` (`f26654e`).
- [x] **Fase 2: `src/interface/teleop/xr/camera_layer.py`.** Fatta il 2026-12-02/03; la decodifica e l'upload sono poi passati su GPU (vedi "Panorama più nitido").
  - Legge `CameraSubscriber` su `5570` e decodifica il JPEG in un thread separato, con PIL o `torchvision` su GPU.
  - Con `eyes=2` divide le due metà; un fotogramma mono va identico ai due occhi.
  - Converte in RGBA, carica su GPU con cupy e manda le due immagini al quad stereo.
  - Nasconde il quad se i fotogrammi sono vecchi.
  - Test unitari con un finto layer, senza GPU.
- [x] **Fase 3: configurazione e avvio.** Un profilo env con `HEAD_CONTROL=headset` e `QUEST_CAMERA=quad`. Va verificato come interagisce con `QUEST_NECK=follow`. Poi ordine di avvio e guide (`02_SIM_TELEOP_SESSION.md`, `docker/teleop_terminator.sh`). Questi file stanno in `sonic_h2_env` su `main`: si cambiano solo dopo che la feature funziona.
  **Stato (2026-12-04):** fatto. Con Isaac e il visore è stato provato il percorso `pano` (2026-12-03/04); i controlli rimandati sono più sotto.
  - `teleop_terminator.sh`: `QUEST_CAMERA=off|quad`, `SIM_BACKEND=mujoco|isaac` (riquadro SIMULATOR con `start_isaac.sh sim`, il runtime aspetta `rt/lowstate`), `ISAAC_ARGS` (con `quad`, di default camera stereo in streaming; con `--hands` il runtime parte con `--hand-backend inspire`).
  - `HEAD_CONTROL` si può impostare per una sessione (`run_h2_teleop_head_adjust.sh` dà la precedenza alla variabile d'ambiente). Scelta del 2026-12-03: testa fissa e quad fisso. Se si usano `headset` e `follow` insieme compare un avviso, perché il robot girerebbe due volte.
  - La teleop non avvia mai la sorgente della camera: il quad mostra quello che arriva sulla porta 5570.
  - Guida: `02_SIM_TELEOP_SESSION.md`, sezione 9. `sync_sources()` era già aggiornato (dal 2026-12-04 non serve più: le cartelle sorgente sono montate).

- [x] **Vista immersiva B: panorama 360 stereo (Isaac), 2026-12-03.** La compensazione da sola non dà l'esperienza "alla Unity". Isaac (`--head-cam-pano`) renderizza due camere ODS (equirect 2048x1024 per occhio, circa 14 ms) dal punto della camera della testa, con il guscio della testa nascosto. I fotogrammi hanno `projection=equirect` e il visore li mostra su un `EquirectLayer` stereo infinito: guardarsi intorno è immediato. Si lancia con `SIM_BACKEND=isaac QUEST_CAMERA=pano`. Verificato senza visore (Isaac headless più ricevitore: orientamento giusto, 10 fps headless, RTF circa 1). Da provare col visore: che il runtime CloudXR supporti `XR_KHR_composition_layer_equirect2` (la stringa è nella libreria), il verso sinistra/destra, il comfort quando il busto oscilla camminando. Poi si valuta la **A**: Isaac che renderizza direttamente nel visore, come Unity. **Provata col visore il 2026-12-03:** la sfera funziona, il verso è giusto, una presa al tavolo riuscita. Isaac headless di default; la banda si stacca con `9` nel riquadro SIMULATOR (`./start_isaac.sh keys`). In sessione completa RTF circa 0,85.
- [~] **Panorama più nitido senza perdere fps, 2026-12-04.** Con 2048 px per 360° la vista è sgranata (~5,7 px/grado contro ~25 del Quest 3); con `--head-cam-res 4096x2048` Isaac scendeva a RTF 0,64 e Televiz a ~30 fps.
  - Isaac (`h2_isaac_env` 9677d34): lettura del frame e JPEG su GPU (nvjpeg), RTF 1,00 a 4096×2048, 10 fps, età ~18 ms (`tools/pano_bench.sh`).
  - Visore (questo branch): `GpuUploader` in `xr/camera_layer.py` carica l'RGB sulla GPU nel thread del decoder (buffer pinned, alpha aggiunto su GPU, 3 coppie di buffer a rotazione); il thread di Televiz fa solo `submit`. Misure su 8192×2048: decodifica PIL 45 ms (resta su CPU), `to_rgba` 54 ms eliminato, upload 4,5 ms, nel thread che disegna 0,001 ms. `PicoReader` non gira più a vuoto (sleep 0,5 ms invece di 1 µs). Riga `[Camera]` ogni 5 s nel pannello QUEST: frame decodificati/mostrati/scaduti, età, ms di decodifica/upload/submit.
  - Col visore a 4096×2048 (12:01): Televiz 68-76 fps (prima ~30), RTF Isaac 1,00 con l'elastico sganciato. Restava la decodifica PIL: 60-125 ms a frame sotto carico, età dei frame 110-260 ms.
  - Decodifica nvjpeg nel visore: `GpuUploader.from_jpeg` con `nvidia-nvimgcodec-cu12[nvjpeg]` (layer nel Dockerfile di `sonic_h2_env`), JPEG decodificato direttamente in memoria GPU: 8,4 ms per 8192×2048 contro 48 ms con PIL + upload. Senza il pacchetto torna da solo alla CPU; il pannello QUEST dice quale percorso usa (`camera frames: GPU (nvjpeg) decode`). Gli `[ERROR]` di nvTIFF/nvJPEG2000 all'import sono innocui (formati non installati). Col visore (12:19, 4096×2048): `camera frames: GPU (nvjpeg) decode`, Televiz 70-72 fps, 10 aggiornamenti/s, RTF ~1,0, età ~115 ms, "molto fluido". Ma `decode` ~55 ms invece di 7: `from_jpeg` aspettava lo stream CUDA di default, che si sincronizza con tutto il lavoro GPU del processo (render di Televiz). Ora decodifica sul proprio stream (`cuda_stream=`, commit `f938374`) e riusa il buffer: con un carico GPU simulato 8,6 ms contro 16,5. **Unica cosa che resta di questa voce:** rivedere col visore la riga `[Camera]` (attesi `decode` ~10 ms ed età ~60 ms). La modalità `GPU_ONLY` di nvimgcodec non è supportata su questa GPU e non serve: la parte Huffman non era il problema.
- [x] **Compensare l'orientamento della sfera: implementato il 2026-12-04, provato col visore lo stesso giorno (il mondo resta fermo).** Isaac (`h2isaac/pano_pose.py`) manda in `CameraFrame.orientation` la rotazione di `head_yaw_link` rispetto allo yaw del bacino; `pano_layer_quat` in `camera_layer.py` la porta negli assi OpenXR e aggiunge lo yaw del visore alla calibrazione VR_3PT (`mark_camera_heading`); il layer chiama `set_placement` insieme a ogni `submit`. `QUEST_PANO_COMP=0` la spegne. Da verificare col visore: guardando di lato e in basso il mondo resta fermo; nessun ritardo visibile tra immagine e posa (se RTX consegna il fotogramma con un render di ritardo, l'orientamento va preso un render prima).
- [x] **Note originali sulla compensazione** (risolto dalla compensazione della sfera, voce sopra). Guardando in basso verso il busto la vista peggiora. Causa principale: le camere ODS sono su `head_yaw_link`, che sta sul busto; con `QUEST_NECK=follow` il visore piega il busto (neck target di VR_3PT), quindi la sfera ripresa si inclina mentre nel visore resta fissa, e la rotazione arriva due volte. **Non** usare `QUEST_NECK=fixed` per risolverlo: con la sfera l'operatore è in prima persona, come nell'addestramento di SONIC, e `follow` è la modalità giusta per la policy. Piano: Isaac mette nell'header del fotogramma l'orientamento della camera (rispetto a un riferimento con la gravità, yaw del bacino); `CameraQuadLayer` imposta la posa dell'`EquirectLayer` con la rotazione inversa, così il mondo resta fermo. Restano i limiti del formato ODS verso i poli (stereo che si annulla in basso) e la deformazione degli oggetti vicini (busto a 30-50 cm): eventualmente IPD che sfuma verso i poli.
- [ ] **Isaac si è fermato senza errori** (sessione 20261203-132730, 13:32:30): nessuna traccia nel log, niente OOM; il runtime si ferma 2 s dopo ("robot state timed out"). Sospetto il riquadro SIMULATOR headless (uscita da `keys` con `q`/Invio o Ctrl+C ferma Isaac): controllare cosa mostra il riquadro e, se è un tasto, chiedere conferma prima di fermare Isaac.
- [ ] **Controlli rimandati della fase 3:** il quad sparisce entro 0,5 s se i fotogrammi si fermano; la teleop si chiude in fretta con un Ctrl+C.
- [x] **Test della camera dentro il container:** risolto il 2026-12-04. `sonic_h2_env` monta le cartelle sorgente di `sonic_repo` nel container (bind mount): `sync_sources()` non c'è più e codice e test sono sempre quelli dell'host.
- [ ] **Poi la vista A:** Isaac che renderizza direttamente nel visore, come Unity.
- [ ] **Fase 4: misure in simulazione con Isaac acceso.** Latenza, frame persi e carico GPU. Poi si regolano distanza, dimensione e `stereo_baseline_mm` del quad.
- [x] **Fase 5 (opzionale): vista più ampia** con `CylinderLayer` o `EquirectLayer`. Superata dalla vista immersiva B (`EquirectLayer` stereo, `QUEST_CAMERA=pano`). Il `ProjectionLayer` agganciato alla testa è sconsigliato: senza compensare la posa della testa dà nausea.

## Rischi noti

- Con Televiz, `xrWaitFrame` e `xrEndFrame` girano davvero, quindi la sessione può cambiare stato in modo diverso da oggi.
- Isaac, la codifica CloudXR e Televiz usano tutti la stessa GPU.
- **Robot vero:** il firmware attuale di `videohub` serve un solo occhio, quindi nel visore l'immagine sarà mono finché non cambia il firmware.
