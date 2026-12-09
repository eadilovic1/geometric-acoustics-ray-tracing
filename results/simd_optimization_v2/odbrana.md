# Odbrana SIMD optimizacije

**Gdje se gubilo vrijeme?** AVX2 je računao energiju i druge akustičke
veličine za osam zraka odjednom. Kad bi trebalo pronaći površinu udara,
svaku zraku je izdvajao i slao u zaseban BVH4 obilazak. U maloj prostoriji
je taj dio trošio približno dvije trećine instrumentiranog AVX2 trasiranja.

**Šta smo napravili?** Za male scene svih osam zraka direktno testiramo prema
jednom trouglu, zatim nastavljamo do sljedećeg. Svaka SIMD traka zadržava svoj
najbliži presjek. Imamo isti Möller–Trumbore test, istu simulaciju refleksije
i isto sjeme. Ako dvije površine imaju jednaku udaljenost, odluku donosi
postojeći BVH4. Za veće scene BVH4 ostaje brži način da se preskoči većina
trouglova.

**Kako znamo da je rezultat isti?** Za svih pet veličina od 50.000 do milion
zraka brojači i zbir energije odgovaraju početnom AVX2 buildu. Posebno smo
testirali pakete s 1, 7, 8, 9, 17 i 1003 zrake. Dvije provjere energije koje
porede Serial s različitim SIMD RNG tokom padaju i na početnom buildu.
Postojeći prag od 5% ostao je isti.

**Zašto nismo zadržali presjek ravnina kutije?** Bio je brži, ali je nekoliko
zraka dobilo drugačiju putanju i konačna energija se promijenila. Broadcast
materijala nije samostalno ubrzao izvorni AVX2 radnik.

**Zašto ukupno ubrzanje nije isto kao ubrzanje trasiranja?** Nakon trasiranja
još treba sintetizovati impulsni odziv i konvoluirati ga s ulaznim zvukom.
Optimizovani dio može biti mnogo brži dok te faze i dalje koštaju slično.
OpenMP koristi više niti. Njegovo ubrzanje prikazujemo odvojeno od SIMD-a.


**Rezultat na 250.000 zraka.** Medijana trasiranja pala je s 3,602 s
(Serial) i 1,518 s (AVX2 BVH4) na 0,730 s (novi AVX2). To je 4,94? prema
Serial i 2,08? prema postoje?em AVX2. S osam OpenMP niti i rasporedom
guided trasiranje je trajalo 0,261 s. To je 13,78? kombinovano ubrzanje.
Zbir faza sa sintezom i konvolucijom ubrzan je 2,26? samo vektorizacijom
i 2,87? u kombinaciji s OpenMP-om.
