# Acquisition et visualisation IQ — HackRF One / USRP B210 / RTL-SDR

Modules et scripts :

- `hackrf_iq_capture.py` : acquisition pilotée directement via `libhackrf`
  (module Python `hackrf`), écriture en IQ int16 ou float32 little-endian ;
- `hackrf_iq_viewer.py` : spectre moyenné 1024 points × 128 segments, avec
  un curseur pour parcourir la durée de l'acquisition ;
- `live_capture.py` : sources temps réel HackRF One / USRP B210 / RTL-SDR
  et tampon circulaire pour l'onglet **Live signal** ;
- `digitizer_gui.py` : interface Tkinter complète (acquisition, spectre,
  spectrogramme, live signal).

## Environnement virtuel

Créer l'environnement virtuel :

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

La bibliothèque système `libhackrf.so.0` est nécessaire pour le HackRF
(Debian/Ubuntu : `sudo apt install libhackrf0`), ainsi que Tkinter pour
l'interface graphique (`sudo apt install python3-tk`). Le RTL-SDR utilise
`librtlsdr` (`sudo apt install rtl-sdr`) et le paquet Python `pyrtlsdr`,
déjà présent dans `requirements.txt`.

## Acquisition

Valeurs par défaut : **100 MHz, 10 Méch/s, LNA actif à 8 dB, VGA à 20 dB**.

```bash
# Acquisition de 2 s avec les valeurs par défaut
.venv/bin/python hackrf_iq_capture.py -t 2 -o capture.iq

# Exemple avec réglages explicites
.venv/bin/python hackrf_iq_capture.py -f 433.92e6 -s 8e6 -g 24 --lna-gain 24 -t 2 --amp -o capture.iq

# Enregistrement en flottants 32 bits little-endian
.venv/bin/python hackrf_iq_capture.py -t 2 --format float32_le -o capture_f32.iq
```

Paramètres validés avant l'ouverture du matériel :

| Option | Valeurs | Défaut |
|---|---|---|
| `-f, --freq` | 1 MHz à 6 GHz | 100 MHz |
| `-s, --fs` | 2 à 20 Méch/s | 10 Méch/s |
| `-g, --gain` (VGA) | 0 à 62 dB par pas de 2 | 20 dB |
| `--lna-gain` | 0, 8, 16, 24, 32, 40 dB | 8 dB (LNA actif) |
| `--amp` | ampli RF (~11 dB nominal) | désactivé |
| `--format` | `int16_le` ou `float32_le` | `int16_le` |
| `-t, --duration` | durée en secondes | 1 s |

Le fichier produit est brut, sans en-tête : `I0, Q0, I1, Q1, …` en
`int16_le` (4 octets/échantillon complexe) ou `float32_le`
(8 octets/échantillon, valeurs normalisées dans [-1, 1]). Un JSON de
métadonnées est écrit à côté.

Ce JSON est compatible avec le descripteur d'acquisition attendu par
`../RF_transpondeur_characterization_with_DVB_analysis` : il contient
`descriptor`, `version`, `f0_hz`, `sample_rate_hz`, `format`, `signal_file`,
`bandwidth_hz`, `source`, `scale`, `full_scale` et `n_samples`, en plus des
métadonnées détaillées du projet (`iq_file`, gains, filtre, etc.). Le projet
d'analyse DVB peut donc l'utiliser directement via `--descriptor` ou son
interface graphique.

## Visualisation

```bash
# En passant le fichier IQ
.venv/bin/python hackrf_iq_viewer.py capture.iq

# En passant directement le descripteur JSON
.venv/bin/python hackrf_iq_viewer.py capture.iq.json
```

Si le JSON est passé, son contenu est utilisé pour retrouver le fichier IQ
(clé `iq_file`, sinon déduction en retirant `.json`) et pour lire Fs et la
fréquence centrale. Les options `--fs` et `--freq` restent prioritaires.

- spectre bleu : moyenne globale sur 128 segments de 1024 points répartis sur
  toute l'acquisition ;
- spectre orange : spectre courant à l'instant choisi par le curseur ;
- le slider parcourt la durée ; les flèches gauche/droite avancent d'une trame.

Options utiles :

```bash
# Forcer Fs et la fréquence centrale
.venv/bin/python hackrf_iq_viewer.py capture.iq --fs 10e6 --freq 100e6

# Changer la FFT et le nombre de moyennes
.venv/bin/python hackrf_iq_viewer.py capture.iq --nfft 2048 --averages 256

# Lisser le spectre courant sur 128 trames consécutives
.venv/bin/python hackrf_iq_viewer.py capture.iq --current-averages 128
```

## Interface graphique

```bash
.venv/bin/python digitizer_gui.py
```

Interface sombre de type analyseur de spectre, avec en-tête, témoins,
bandeaux de mesures et panneaux de réglages.

## Captures d'écran — signal réel HackRF One

Capture réelle effectuée avec le HackRF One à **F0 = 100 MHz**,
**Fs = 10 Méch/s**, pendant **1 s**, en **int16_le**. La bande 95–105 MHz
contient plusieurs porteuses FM ; la raie à 100 MHz est le résidu de
l'oscillateur local.

| Spectre réel | Spectrogramme réel |
|:---:|:---:|
| ![Spectre réel HackRF 100 MHz / 10 Méch/s](docs/screenshots/spectrum_real_hackrf_100mhz_10msps.png) | ![Spectrogramme réel HackRF 100 MHz / 10 Méch/s](docs/screenshots/spectrogram_real_hackrf_100mhz_10msps.png) |

**Extraction d'un segment réel** — porteuse à 99,55 MHz, bande 300 kHz.

![Extraction d'un segment réel](docs/screenshots/extraction_real_hackrf_100mhz_10msps.png)

### Autres modes

| Acquisition — HackRF One | Acquisition — RTL-SDR |
|:---:|:---:|
| ![Acquisition HackRF One](docs/screenshots/acquisition_hackrf.png) | ![Acquisition RTL-SDR](docs/screenshots/acquisition_rtl.png) |

### Live signal — USRP B210

Flux réel USRP B210 à **F0 = 100 MHz**, **Fs = 10 Méch/s**, gain **30 dB**.
Spectre de 1024 points moyenné sur 32 trames (tiers supérieur) et
spectrogramme vertical de 1024 × 256 salves (deux tiers inférieurs), avec
un axe des fréquences partagé, fenêtre de Hann et plage de 80 dB.

![Onglet Live signal avec l'USRP B210](docs/screenshots/live_mode_usrp_b210.png)

*Vue complète de l'onglet **Live signal** : spectre moyenné, spectrogramme
vertical, réglages et bouton d'arrêt. Le détail des deux tracés est donné
ci-dessous.*

![Détail spectre et spectrogramme live USRP B210](docs/screenshots/live_signal_usrp_b210.png)

Quatre onglets :

1. **Acquisition** : choix du numériseur (**HackRF One** par défaut,
   **USRP B210** ou **RTL-SDR**), fréquence, Fs, **format IQ**
   (`int16_le` ou `float32_le`), durée et fichier de sortie. Pour le
   HackRF : gains LNA/VGA, ampli RF et index de l'appareil.
   Pour l'USRP : gain RX (0–76 dB) et arguments UHD (`type=b200`,
   `serial=...`). Pour le RTL-SDR : gain `AUTO` ou valeur discrète du
   tuner, correction PPM, bias tee et index du dongle. Le bouton
   **HORODATER** met à jour l'horodatage du nom de fichier proposé.
   L'acquisition tourne dans un thread séparé ; le bouton « Arrêter »
   finalise proprement le fichier partiel. Un bouton permet aussi de charger
   un `.iq` ou son `.json`.

   Les champs propres au numériseur non sélectionné sont masqués : le mode
   HackRF affiche LNA/VGA/ampli RF, le mode USRP le gain RX et les arguments
   UHD, le mode RTL-SDR le gain, la correction PPM et le bias tee.

   Le mode USRP B210 utilise le driver UHD et nécessite les bindings Python
   UHD (`import uhd`). Le paquet système `libuhd` seul ne suffit pas :
   installer `python3-uhd` ou compiler UHD avec le support Python. Si les
   bindings Python existent mais sont liés à une ancienne `libuhd`, le
   module tente de précharger la bibliothèque système compatible et de
   localiser les images UHD (firmware B210).

   Le mode RTL-SDR utilise `pyrtlsdr` et `librtlsdr`. Plages appliquées :
   24–1766 MHz, 225–300 kéch/s ou 0,9–3,2 Méch/s. Le RTL-SDR ne descend
   pas en dessous de 24 MHz (sauf direct sampling, non exposé).
2. **Spectre** : spectre courant FFT paramétrable (256 à 8192 points),
   moyenné sur un nombre de salves paramétrable (1 à 256), avec :
   - détecteur moyenne ou max hold ;
   - fenêtre de pondération (Hann, Hamming, Blackman, Blackman-Harris,
     rectangulaire, flat-top) ;
   - zoom de fréquence (pleine bande à 1/16) ;
   - niveau de référence et échelle verticale (1 à 20 dB/div) ;
   - bouton « Auto réf. » et marqueur de pic ;
   - enregistrement de la figure en PNG/PDF/SVG.
3. **Spectrogramme** : fenêtre jusqu'à **4096 × 4096 points**, avec :
   - points FFT (128 à 4096) et nombre de salves (128 à 4096) ;
   - moyennes par colonne (1 à 8) et détecteur moyenne / max hold ;
   - fenêtre de pondération, zoom de fréquence, palette (viridis par
     défaut) et plage dynamique ;
   - slider qui décale la fenêtre temporelle et recalcule l'image ;
   - **extraction d'un segment spatio-temporel** : glisser au clic gauche
     pour tracer un rectangle temps-fréquence, puis clic droit dans le
     rectangle pour ouvrir la fenêtre de nommage. L'extrait est centré sur
     la bande sélectionnée, filtré par FFT, décimé au plus juste (marge de
     10 %) et écrit en IQ int16 ou float32 (format sélectionnable) avec un
     descripteur JSON compatible avec
     `../RF_transpondeur_characterization_with_DVB_analysis`. Les extraits
     sont enregistrés par défaut dans le sous-dossier `extracts/` de la
     capture source ;
   - enregistrement de la figure.
4. **Live signal** : spectre moyenné et spectrogramme défilant calculés en
   temps réel à partir du numériseur configuré dans l'onglet Acquisition
   (mêmes fréquence, Fs et gains). Un bouton **DÉMARRER / ARRÊTER** pilote
   le flux, sans écriture de fichier. Rafraîchissement à **10 Hz** :
   - spectre : points FFT (256 à 8192), moyennage (1 à 256) et fenêtre de
     pondération ;
   - spectrogramme : points FFT (128 à 4096), nombre de salves affichées
     (64 à 2048), fenêtre de pondération, plage dynamique et palette ;
   - marqueur de pic, échelle automatique lissée et enregistrement de la
     figure en PNG/PDF/SVG.
   Le moyennage du spectre est glissant sur les trames d'affichage
   successives ; le spectrogramme ajoute une colonne par mise à jour et
   **défile verticalement** (temps en ordonnée). Le spectre occupe le
   **tiers supérieur** de la hauteur et le spectrogramme les **deux tiers
   inférieurs** ; les deux partagent le même axe des fréquences, donc les
   échelles spectrales sont alignées. Aucun fichier IQ n'est écrit en mode
   live. Le live et l'acquisition fichier sont **mutuellement exclusifs** : il
   faut arrêter l'un pour lancer l'autre. Les paramètres du numériseur sont
   lus au démarrage du live ; les réglages de points FFT, de moyennage et de
   fenêtres restent modifiables pendant le flux.

Par défaut, les captures sont écrites dans `captures/`. Le JSON de
métadonnées est produit automatiquement et peut être passé au viewer ou au
bouton de chargement.

## Lecture du fichier

Avec NumPy :

```python
import numpy as np
# fichier int16_le
raw = np.fromfile("capture.iq", dtype="<i2")
iq = raw[0::2] + 1j * raw[1::2]

# fichier float32_le
raw = np.fromfile("capture_f32.iq", dtype="<f4")
iq = raw[0::2] + 1j * raw[1::2]
```

Pour les fichiers `float32_le`, `scale` vaut `1.0` dans le descripteur ; les
valeurs sont déjà normalisées dans [-1, 1].
