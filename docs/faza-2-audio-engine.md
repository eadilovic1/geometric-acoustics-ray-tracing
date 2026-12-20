# Faza 2 | Kontinuirani audio

Windows koristi postojeći WinMM preko waveOut s CALLBACK_EVENT. WAVE_MAPPER bira uređaj koji prihvata 48 kHz stereo PCM16 kroz sistemski audio sloj. Ako otvaranje ili priprema ne uspije, panel prikazuje grešku. Ne pretpostavljamo fizičku frekvenciju DAC-a. Nema dodatnog SDK-a. Na drugim sistemima ostaje simulirani callback. Offline PlayStereo i WAV eksport su sačuvani.

LiveAudio.h i LiveAudio.cpp definišu Device::Start/Stop, Mixer::Set/Controls/Render i LoadClip. Jedna kontrolna nit objavljuje nepromjenjive mono klipove u osam slotova s dva buffera po slotu. Tek nakon što audio nit potvrdi promjenu prethodni se slot može prepisati i osloboditi. Pri uklanjanju postoji ograničeno zadržavanje stare banke do ponovne upotrebe ili gašenja. Svaki glas ima nezavisan kursor, mute, solo i rampu gaina. Pause zamrzava sve kursore. Stop zatvara sesiju. Loop vraća čitanje na početak bez pražnjenja istorije. Limiter koristi zajednički faktor za oba kanala. PCM iz druge frekvencije se prevzorkuje prije objave.

Render ne učitava, ne čeka, ne preuzima shared_ptr vlasništvo, ne zaključava mutex i ne kreira planove. Audio pumpa čeka na uređaj izvan Render, drži tri pripremljena bloka i broji pražnjenja reda. Pri gašenju budi se i pridružuje nit pa se resetuju i vraćaju Windows bufferi. Pri promjeni scene uništava se sesija. Uređaj i subjektivni zvuk zahtijevaju provjeru na korisničkom računaru.

## Međufazni test

Release LiveAudioTests je prošao. Za 5.626 poziva po kombinaciji uz B=256, rok 5,333 ms, [CSV](faza-2-audio-engine.csv) prikazuje učitavanje, prosjek i maksimum bez konvolucije. Za 1/2/4 pune pjesme učitavanje je trajalo 10,67/23,48/51,02 ms, prosjeci 2,79/4,88/8,03 µs. Brojač C++ operator new na pozivnoj niti i brojač promašenih rokova ostali su nula. Test prolazi kraj svih klipova, zasebne kursore, pauzu, nastavak, petlju, stop bez uređaja, dodavanje, uklanjanje, solo, mute i provjeru konačnih vrijednosti. Ne mjeri kašnjenje do zvučnika. Dugotrajni test je u Fazi 4.

Pokretanje iz korijena nakon Release konfiguracije

```powershell
cmake --build build --target LiveAudioTests --parallel 4
./build/src/LiveAudioTests.exe
```

## Integracija sa Fazom 4

Session::UseLoader obavlja WAV I/O na zasebnoj niti. Session::Sync iz GUI-a mijenja zahtjev samo za novi ID, uklanjanje ili promjenu putanje. Po slotu se zadržava samo posljednji zahtjev. U finalnom toku Mixer::Render priprema zvuk u DSP niti. Playout::Callback preuzima gotov stereo blok pomoću atomskih indeksa bez mutex operacija. Njegov test također provjerava operator new. Nakon poziva slijede konverzija u PCM16 i waveOutWrite na niti uređaja. Brojač callbacka ne uključuje trošak drivera.

Prva verzija reda za tri bloka imala je dva pražnjenja u deset minuta. Finalna verzija koristi četiri bloka, povišen prioritet DSP niti i na Windowsu traži period tajmera od 1 ms samo dok nit radi. To može povećati potrošnju energije. S tri WinMM buffera na 1024/48000 ukupni kapacitet je 149,33 ms zvuka, plus sistemski izlaz. Pauza i promjene kontrola čuju se nakon već predanih blokova. Kapacitet nije mjerenje fizičke latencije.

Dodatna provjera ./build/src/LiveAudioTests.exe --device s masterom na nuli dva puta otvara uređaj, asinhrono učitava četiri pjesme, provjerava napredovanje, pauzu i uklanjanje izvora te zatvara uređaj. Prva provjera s tri bloka je prošla uz 0 pražnjenja i 0 prekoračenja callbacka u oba ciklusa.

Nakon integracije Windows MMCSS i ponovne upotrebe memorije u Fazi 4, oba ciklusa --device su prošla s 0 pražnjenja. I [desetominutni WinMM test pune scene](faza-4-device.csv) prošao je bez pražnjenja i prekoračenja trajanja callbacka. Master je bio utišan. Detalji i ranija neuspješna mjerenja su u [izvještaju Faze 4](faza-4-realtime.md).
