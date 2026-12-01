# Prenosný model robota `.rpprobot`

Robot Planner 0.4 zavádza nemenný katalóg robotických modelov. Balík je ZIP s príponou `.rpprobot`; po importe sa ukladá do `ProgramData\RobotPlanner\robot-models\<model-id>\<version>` a pracovisko odkazuje na presnú dvojicu ID/verzia.

## Obsah balíka

- `manifest.json` používa schému `robot-planner.robot-model/v1`. Obsahuje stabilné ID, semantickú verziu, stav, sériovú topológiu, odkazy na base/flange/tool link, kanonicky zoradené osi a explicitné povolené kontakty.
- `robot.urdf` je zdroj kinematickej štruktúry v metroch a radiánoch.
- `meshes/visual` a `meshes/collision` obsahujú STL alebo OBJ aktíva, na ktoré URDF skutočne odkazuje.
- `bindings/<adapter>.json` mapuje všetky osi v kanonickom poradí na index, znamienko, jednotku a nulový offset kontroléra.
- `validation/reference_poses.json` obsahuje referenčné konfigurácie, očakávanú pózu príruby a výslovne zadané pozičné a uhlové tolerancie.
- `provenance.json` eviduje pôvod, licenciu a konverziu.
- `SHA256SUMS` pokrýva každý ostatný súbor balíka.

Import odmieta absolútne cesty, `..`, spätné lomky, symlinky, šifrované položky, názvy odlišné iba veľkosťou písmen, kompresné bomby, neúplné kontrolné súčty, chýbajúce meshes, vetvenia, cykly, odpojené linky, nezhodné jointy a hodnoty mimo limitov. Následne URDF skompiluje v MuJoCo 3.13.0 a porovná referenčné FK pózy. Balík označený ako `validated` neprejde, ak referenčné pózy alebo neočakávané kontakty zlyhajú.

## Dátový tok

Spoločná správa `JointState.v1` nesie model a verziu, zdroj `controller|simulation|replay`, sekvenciu, zdrojový a prijímací čas, celý zoradený zoznam jointov, polohy a voliteľné rýchlosti. Rotácie sú v radiánoch a posuvy v metroch.

Vývojový graf [dataflow-robot-state.yml](../dataflow-robot-state.yml) obsahuje uzly `joint_state_source`, `mujoco_simulator`, `foxglove_bridge` a `mcap_recorder`. Foxglove bridge počúva predvolene na porte 8765 a publikuje natívne `foxglove.JointStates`. Vstavaný React panel načíta ten istý URDF a aktíva cez autentifikované API Robot Plannera.

Výsledok MuJoCo ani plánovaná trajektória nemajú bezpečnostnú autoritu. API ich takto označuje a neprezentuje ich ako interpoláciu robotického kontroléra.

## API

- `GET /api/v1/robot-models`
- `POST /api/v1/robot-models/import`
- `GET /api/v1/robot-models/{id}/{version}`
- `POST /api/v1/robot-models/{id}/{version}/validate`
- `GET /api/v1/robot-models/{id}/{version}/export`
- `GET /api/v1/robot-models/{id}/{version}/files/{path}`
- `POST /api/v1/robot-models/{id}/{version}/kinematics`
- `POST /api/v1/robot-models/{id}/{version}/plan`

Import a validácia vyžadujú technika, riadiace oprávnenie a nečinné pracovisko. Importovaná revízia sa neprepisuje; zmena sa exportuje pod novou verziou.
