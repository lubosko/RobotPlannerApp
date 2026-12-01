# Tréning AI vision

`train_obb.py` pripraví model YOLO26-OBB z kolekcie `AiVisionDataset.v1`.
Existujúce rozpoznávanie nemení. Beží samostatne na CPU v `.venv-yolo`;
nič neinštaluje. Ultralytics používa licenciu AGPL-3.0.

Spustenie z koreňa projektu (rovnaké argumenty použije server pri vytvorení
procesu na pozadí):

```powershell
.venv-yolo\Scripts\python.exe vision_lab\train_obb.py --dataset tmp\ai-dataset --output tmp\ai-training-001 --model yolo26n-obb --epochs 100 --imgsz 640 --val-fraction 0.2 --seed 0 --workers 0
```

Server má použiť absolútne cesty a pre každý tréning nový výstupný priečinok.
Štandardný výstup a chyby procesu môže zachytiť do vlastného záznamu. Proces
sa sám stará o `YOLO_CONFIG_DIR` v `vision_lab/runs/config`, vypína `sync`
pred importom Ultralytics a zakazuje automatickú inštaláciu závislostí.
Predtrénované váhy sa stiahnu pri prvom použití do výstupu; ak existujú
v `tmp/yolo26n-obb.pt` (alebo variante `s`), použije sa táto lokálna kópia.

Dáta obsahujú `dataset.json`, obrázky PNG v `images/` a textové označenia
v `labels/`. Každý riadok označenia má index triedy a osem normalizovaných
súradníc rohov. Prázdny súbor znamená pozadie. Vyžadujú sa aspoň dva
označené obrázky, súvislé indexy tried od nuly a neprázdna trénovacia aj
validačná množina. Explicitné rozdelenie sa zachová; ostatné snímky rozdelí
seed. Nástroj obrázky neorezáva, vo výstupe pripraví kópie dvojíc obrázok–označenie.

Predvolené nastavenia: 100 epoch, early stopping s trpezlivosťou 20 epoch,
640 pixelov, batch 2, CPU, nula pracovníkov načítania. Augmentácia používa
rotáciu ±180°, horizontálne aj vertikálne prevrátenie s pravdepodobnosťou 0,5,
`hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `mosaic=0`.
Ostatné hodnoty sú predvolené hodnoty nainštalovanej verzie Ultralytics.

Server číta atómovo nahrádzaný `progress.json`: stav, dokončená epocha,
plánovaný počet epoch, metriky, chyba a čas UTC. Stavy sú `starting`,
`training`, `exporting`, `done`, `failed`. Návratový kód 2 znamená chybu
vstupného kontraktu alebo parametrov tréningu, 1 inú chybu, 0 úspech.
Chyby syntaktického spracovania CLI hlási štandardný argparse kódom 2.

Výstup obsahuje `data.yaml`, `split.json`, kópie dát v `dataset/`, váhy
a tréningové záznamy v `train/`, `model.onnx` a `result.json`. Výsledok
obsahuje triedy, montáž, rozmer vstupu, precision, recall, mAP50,
mAP50-95 z opätovnej validácie najlepších váh, časy tréningu a exportu,
SHA-256 ONNX, verzie knižníc a názvy i skutočné tvary výstupov.
Čas tréningu nezahŕňa sťahovanie váh ani následnú validáciu;
čas exportu zahŕňa kontrolnú inferenciu ONNX Runtime na validačnom obrázku.
Export zachováva end-to-end hlavu bez NMS. Úspešný test infraštruktúry
nepreukazuje presnosť rozpoznávania dielov; tú treba zmerať na reálnych dátach.

Overenie bez zásahu do robota:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_vision_lab_train
```

Test vytvára syntetické obdĺžniky v jedinečných priečinkoch `tmp/t038-*`,
ktoré ponecháva na diagnostiku. Ak `.venv-yolo` existuje, spustí aj jednu
epochu pri 64 pixeloch a kontrolu ONNX; inak tento test preskočí.
