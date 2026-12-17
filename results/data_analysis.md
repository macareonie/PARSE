# Dataset analysis

Source: `data/processed/rated_titles.parquet` (383 rated titles).

## 1. Title counts

### By AniList format

| Format   | Titles |
| -------- | ------ |
| TV       | 312    |
| MOVIE    | 28     |
| ONA      | 21     |
| TV_SHORT | 9      |
| OVA      | 9      |
| SPECIAL  | 4      |

### By release year

| Release Year | Titles |
| ------------ | ------ |
| 1989         | 1      |
| 1998         | 1      |
| 2001         | 2      |
| 2006         | 2      |
| 2007         | 1      |
| 2008         | 3      |
| 2009         | 3      |
| 2010         | 8      |
| 2011         | 17     |
| 2012         | 14     |
| 2013         | 22     |
| 2014         | 29     |
| 2015         | 36     |
| 2016         | 32     |
| 2017         | 38     |
| 2018         | 28     |
| 2019         | 29     |
| 2020         | 22     |
| 2021         | 20     |
| 2022         | 19     |
| 2023         | 22     |
| 2024         | 20     |
| 2025         | 11     |
| 2026         | 3      |

### By release season

| Season  | Titles |
| ------- | ------ |
| FALL    | 113    |
| SPRING  | 95     |
| SUMMER  | 89     |
| WINTER  | 85     |
| Unknown | 1      |

Unknown entry is "Love Live! μ's Final Love Live! Opening Animation", a one of anomaly title that preceded a live concert

## 2. Score distribution by release year

This is a view by the titles' release year, not the date you rated them; given
that many ratings were assigned later, it is only an indirect view of taste
drift. Interpret years with few titles cautiously.

| Release Year | 5   | 6   | 7   | 8   | 9   | 10  | Mean Score | Median Score |
| ------------ | --- | --- | --- | --- | --- | --- | ---------- | ------------ |
| 1989         | 0   | 0   | 0   | 1   | 0   | 0   | 8.0        | 8.0          |
| 1998         | 0   | 0   | 0   | 0   | 1   | 0   | 9.0        | 9.0          |
| 2001         | 0   | 0   | 0   | 1   | 0   | 1   | 9.0        | 9.0          |
| 2006         | 0   | 1   | 1   | 0   | 0   | 0   | 6.5        | 6.5          |
| 2007         | 0   | 0   | 1   | 0   | 0   | 0   | 7.0        | 7.0          |
| 2008         | 0   | 1   | 1   | 1   | 0   | 0   | 7.0        | 7.0          |
| 2009         | 0   | 0   | 1   | 1   | 1   | 0   | 8.0        | 8.0          |
| 2010         | 0   | 2   | 5   | 1   | 0   | 0   | 6.88       | 7.0          |
| 2011         | 0   | 2   | 14  | 1   | 0   | 0   | 6.94       | 7.0          |
| 2012         | 0   | 1   | 12  | 1   | 0   | 0   | 7.0        | 7.0          |
| 2013         | 0   | 3   | 14  | 4   | 1   | 0   | 7.14       | 7.0          |
| 2014         | 0   | 7   | 11  | 9   | 1   | 1   | 7.24       | 7.0          |
| 2015         | 0   | 2   | 24  | 9   | 1   | 0   | 7.25       | 7.0          |
| 2016         | 0   | 7   | 13  | 10  | 1   | 1   | 7.25       | 7.0          |
| 2017         | 0   | 5   | 24  | 9   | 0   | 0   | 7.11       | 7.0          |
| 2018         | 0   | 4   | 18  | 6   | 0   | 0   | 7.07       | 7.0          |
| 2019         | 0   | 1   | 22  | 6   | 0   | 0   | 7.17       | 7.0          |
| 2020         | 0   | 1   | 14  | 7   | 0   | 0   | 7.27       | 7.0          |
| 2021         | 0   | 6   | 12  | 1   | 1   | 0   | 6.85       | 7.0          |
| 2022         | 0   | 1   | 14  | 4   | 0   | 0   | 7.16       | 7.0          |
| 2023         | 1   | 2   | 10  | 8   | 1   | 0   | 7.27       | 7.0          |
| 2024         | 2   | 5   | 10  | 1   | 2   | 0   | 6.8        | 7.0          |
| 2025         | 0   | 3   | 2   | 3   | 3   | 0   | 7.55       | 8.0          |
| 2026         | 0   | 0   | 0   | 3   | 0   | 0   | 8.0        | 8.0          |

## 3. Liked titles by year

The project defines `liked = 1` as a score of 8 or higher (`Score >= 8`).

| Release Year | Liked Titles | Total Titles | Liked Share |
| ------------ | ------------ | ------------ | ----------- |
| 1989         | 1            | 1            | 100.0%      |
| 1998         | 1            | 1            | 100.0%      |
| 2001         | 2            | 2            | 100.0%      |
| 2006         | 0            | 2            | 0.0%        |
| 2007         | 0            | 1            | 0.0%        |
| 2008         | 1            | 3            | 33.3%       |
| 2009         | 2            | 3            | 66.7%       |
| 2010         | 1            | 8            | 12.5%       |
| 2011         | 1            | 17           | 5.9%        |
| 2012         | 1            | 14           | 7.1%        |
| 2013         | 5            | 22           | 22.7%       |
| 2014         | 11           | 29           | 37.9%       |
| 2015         | 10           | 36           | 27.8%       |
| 2016         | 12           | 32           | 37.5%       |
| 2017         | 9            | 38           | 23.7%       |
| 2018         | 6            | 28           | 21.4%       |
| 2019         | 6            | 29           | 20.7%       |
| 2020         | 7            | 22           | 31.8%       |
| 2021         | 2            | 20           | 10.0%       |
| 2022         | 4            | 19           | 21.1%       |
| 2023         | 9            | 22           | 40.9%       |
| 2024         | 3            | 20           | 15.0%       |
| 2025         | 6            | 11           | 54.5%       |
| 2026         | 3            | 3            | 100.0%      |

## 4. Prequel coverage

- Titles with a prequel: 171
- Rated prequel relationships: 129
- Distinct prequel titles that were rated: 129
- Anime prequel relationships found: 178

## 5. Missing values by field

Empty strings and empty lists count as missing, alongside null values.

| Field                 | Missing | Total | Missing Share |
| --------------------- | ------- | ----- | ------------- |
| MAL ID                | 0       | 383   | 0.0%          |
| Title                 | 0       | 383   | 0.0%          |
| Type                  | 0       | 383   | 0.0%          |
| Episode Count         | 0       | 383   | 0.0%          |
| Score                 | 0       | 383   | 0.0%          |
| Status                | 0       | 383   | 0.0%          |
| AniList Match Found   | 0       | 383   | 0.0%          |
| AniList ID            | 0       | 383   | 0.0%          |
| AniList Format        | 0       | 383   | 0.0%          |
| Source                | 0       | 383   | 0.0%          |
| AniList Episode Count | 0       | 383   | 0.0%          |
| Genres                | 0       | 383   | 0.0%          |
| Tags                  | 0       | 383   | 0.0%          |
| Studios               | 1       | 383   | 0.3%          |
| Release Date          | 0       | 383   | 0.0%          |
| Season                | 1       | 383   | 0.3%          |
| Season Year           | 1       | 383   | 0.3%          |
| Synopsis              | 0       | 383   | 0.0%          |
| Average Score         | 0       | 383   | 0.0%          |
| Popularity            | 0       | 383   | 0.0%          |
| Has Prequel           | 0       | 383   | 0.0%          |
| Prequel MAL IDs       | 212     | 383   | 55.4%         |

## 6. Titles that failed to match AniList

_No data._

## 7. Winter 2027 feature coverage

The season fetch includes TV anime only. Each feature's filled share is the
fraction of listed shows with a non-empty value.

### Coverage summary

| Feature       | Filled | Total Shows | Share Filled |
| ------------- | ------ | ----------- | ------------ |
| Synopsis      | 63     | 66          | 95.5%        |
| Studio        | 66     | 66          | 100.0%       |
| Episode Count | 5      | 66          | 7.6%         |
| Source        | 64     | 66          | 97.0%        |
| Genres        | 64     | 66          | 97.0%        |

Episode count is present for 7.6% of shows; consider excluding it from this season's live evaluation or handling its missingness explicitly.

### Per-show coverage

| AniList ID | MAL ID | Title                                                                                                                | Format | Has Synopsis | Has Studio | Has Episode Count | Has Source | Has Genres |
| ---------- | ------ | -------------------------------------------------------------------------------------------------------------------- | ------ | ------------ | ---------- | ----------------- | ---------- | ---------- |
| 169579     | 56732  | Sekai Saikou no Ansatsusha, Isekai Kizoku ni Tensei suru 2nd Season                                                  | TV     | True         | True       | False             | True       | True       |
| 174427     | 57990  | Zombie no Afureta Sekai de Ore dake ga Osowarenai                                                                    | TV     | True         | True       | False             | True       | True       |
| 177704     | 58934  | MASHLE: Sanma Taisou Shinkakusha Saishuu Shiken-hen                                                                  | TV     | True         | True       | False             | True       | True       |
| 181951     | 59928  | Ookami to Koushinryou: MERCHANT MEETS THE WISE WOLF 2nd Season                                                       | TV     | True         | True       | False             | True       | True       |
| 183960     | 60253  | Isekai Munchkin: HP 1 no Mama de Saikyou Saisoku Dungeon Kouryaku                                                    | TV     | True         | True       | False             | True       | True       |
| 185697     | 60549  | ARCANADEA                                                                                                            | TV     | True         | True       | False             | True       | False      |
| 185699     | 60555  | Ramen Aka Neko: Sono ni                                                                                              | TV     | True         | True       | False             | True       | True       |
| 186741     | 61015  | Himekishi-sama no Himo                                                                                               | TV     | True         | True       | False             | True       | True       |
| 186822     | 61035  | Ki ni Natteru Hito ga Otoko ja Nakatta                                                                               | TV     | True         | True       | False             | True       | True       |
| 187303     | 61135  | Giant Ojou-sama                                                                                                      | TV     | True         | True       | False             | True       | True       |
| 188546     | 61282  | Ore to Yuu-nii!                                                                                                      | TV     | True         | True       | False             | True       | True       |
| 188892     | 61304  | Kuroiwa Medaka ni Watashi no Kawaii ga Tsuujinai 2nd Season                                                          | TV     | True         | True       | False             | True       | True       |
| 189121     | 61324  | BanG Dream! MyGO!!!!! // Ave Mujica                                                                                  | TV     | True         | True       | False             | True       | True       |
| 189323     | 61338  | Shangri-La Frontier 3rd Season                                                                                       | TV     | True         | True       | False             | True       | True       |
| 194030     | 61756  | Gacha wo Mawashite Nakama wo Fuyasu: Saikyou no Bishoujo Gundan wo Tsukuriagero                                      | TV     | True         | True       | False             | True       | True       |
| 196333     | 62100  | Hirayasumi                                                                                                           | TV     | True         | True       | False             | True       | True       |
| 197095     | 62188  | Kaketa Tsuki no Mercedes                                                                                             | TV     | True         | True       | False             | True       | True       |
| 197619     | 62311  | Kekkaishi no Ichirinka                                                                                               | TV     | True         | True       | False             | True       | True       |
| 197620     | 65066  | SEKIRO: NO DEFEAT                                                                                                    | TV     | True         | True       | True              | True       | True       |
| 198728     | 62483  | Kaze wo Tsugumono                                                                                                    | TV     | True         | True       | True              | True       | True       |
| 199337     | 62580  | Shin Samurai-den YAIBA 2                                                                                             | TV     | True         | True       | False             | True       | True       |
| 199590     | 62605  | Matsurika Kanriden                                                                                                   | TV     | True         | True       | False             | True       | True       |
| 200578     | 62808  | Isshiki-san wa Koi wo Shiritai.                                                                                      | TV     | True         | True       | False             | True       | True       |
| 202564     | 62989  | Kakunaru Ue wa                                                                                                       | TV     | True         | True       | False             | True       | True       |
| 203116     |        | Charisma                                                                                                             | TV     | True         | True       | False             | True       | True       |
| 204363     | 63139  | SAKAMOTO DAYS 2nd Season                                                                                             | TV     | True         | True       | False             | True       | True       |
| 204579     | 63174  | Jirai nan desu ka? Chihara-san                                                                                       | TV     | True         | True       | False             | True       | True       |
| 204747     | 63193  | One Punch Man 3 Part 2                                                                                               | TV     | True         | True       | False             | True       | True       |
| 205130     | 63215  | Historié                                                                                                             | TV     | True         | True       | False             | True       | True       |
| 205430     | 63256  | Boukensha License wo Hakudatsu Sareta Ossan Dakedo, Manamusume ga Dekita no de Nonbiri Jinsei wo Ouka Suru           | TV     | True         | True       | False             | True       | True       |
| 206798     | 63350  | Doukyo Shiteiru Kensei no Onna Shishou ga Kawaisugite Mainichi Shiawase desu                                         | TV     | True         | True       | False             | True       | True       |
| 207251     | 63419  | Mairimashita! Iruma-kun: if Episode of Mafia                                                                         | TV     | True         | True       | True              | True       | True       |
| 207328     | 63424  | Yuukyuu no Gusha Asley no, Kenja no Susume                                                                           | TV     | True         | True       | False             | True       | True       |
| 207782     | 63476  | Odebu Akujo ni Tensei Shitara, Naze ka Last Boss Ouji-sama ni Shuuchaku Sareteimasu                                  | TV     | True         | True       | False             | True       | True       |
| 208766     | 63640  | Bless                                                                                                                | TV     | True         | True       | False             | True       | True       |
| 209221     | 63730  | Isekai Tensei Soudouki                                                                                               | TV     | True         | True       | False             | True       | True       |
| 209224     | 63706  | Game Sekai Tensei <Dankatsu>: Gamer wa [Dungeon Shuukatsu no Susume] wo <Hajime kara> Play Suru                      | TV     | True         | True       | False             | True       | True       |
| 209661     | 63763  | Zatsuyou Fuyojutsu-shi ga Jibun no Saikyou ni Kizuku Made                                                            | TV     | True         | True       | False             | True       | True       |
| 209980     | 63822  | Isekai de Cheat Skill wo Te ni Shita Ore wa, Genjitsu Sekai wo mo Musou Suru: Level Up wa Jinsei wo Kaeta 2nd Season | TV     | True         | True       | False             | True       | True       |
| 210157     | 63851  | Love Live! Hasunosora Jogakuin School Idol Club                                                                      | TV     | False        | True       | True              | True       | True       |
| 210199     | 63885  | The Fable 2nd Season                                                                                                 | TV     | True         | True       | False             | True       | True       |
| 211070     | 63970  | Pen to Wappa to Jijitsukon                                                                                           | TV     | True         | True       | False             | True       | True       |
| 211258     |        | Arafou Kenja no Isekai Seikatsu Nikki                                                                                | TV     | True         | True       | False             | True       | True       |
| 213052     | 64374  | Dengeki Daisy                                                                                                        | TV     | True         | True       | False             | True       | True       |
| 213360     | 64439  | Akane-banashi 2nd Season                                                                                             | TV     | True         | True       | False             | True       | True       |
| 213497     | 64467  | Sudachi no Maoujou                                                                                                   | TV     | True         | True       | False             | True       | True       |
| 213498     | 64466  | Nabe ni Dangan wo Ukenagara                                                                                          | TV     | True         | True       | False             | True       | True       |
| 213752     | 64524  | MARRIAGETOXIN 2nd Season                                                                                             | TV     | True         | True       | False             | True       | True       |
| 213877     | 64555  | MURCIÉLAGO                                                                                                           | TV     | True         | True       | False             | True       | True       |
| 214049     | 64600  | Kizuguchi to Houtai                                                                                                  | TV     | True         | True       | False             | True       | True       |
| 214055     | 64608  | Toratsugumi: Tsugumi Project                                                                                         | TV     | True         | True       | False             | True       | True       |
| 214461     | 64665  | Shin no Seijo de aru Watashi wa Tsuihou Saremashita. Dakara Kono Kuni wa Mou Owari desu                              | TV     | True         | True       | False             | True       | True       |
| 214537     | 65644  | Cardfight!! Vanguard Veil Lift                                                                                       | TV     | True         | True       | False             | False      | False      |
| 214969     | 64782  | Akazukin, Tabi no Tochuu de Shitai to Deau.                                                                          | TV     | True         | True       | False             | True       | True       |
| 215695     | 64746  | Komadori Mofmof Parade                                                                                               | TV     | True         | True       | False             | True       | True       |
| 216404     | 64906  | Aoharu Once More                                                                                                     | TV     | True         | True       | False             | True       | True       |
| 216624     | 64950  | Shishite Ikiru SSS-kyuu Hunter                                                                                       | TV     | True         | True       | False             | True       | True       |
| 217008     | 65053  | Shin Oishinbo                                                                                                        | TV     | False        | True       | False             | True       | True       |
| 217070     | 65032  | Futsutsuka na Akujo de wa Gozaimasu ga: Suuguu Chouso Torikae Den Part 2                                             | TV     | True         | True       | False             | True       | True       |
| 217433     |        | Mera×Death: Shinigami to Boku no Ijou na Koi                                                                         | TV     | True         | True       | False             | False      | True       |
| 219505     | 65423  | Pero Pero★Sparkles                                                                                                   | TV     | False        | True       | False             | True       | True       |
| 219548     | 65323  | Spirit Circle                                                                                                        | TV     | True         | True       | True              | True       | True       |
| 219621     | 65326  | Hagure Idol: Jigoku-hen                                                                                              | TV     | True         | True       | False             | True       | True       |
| 219866     | 65437  | Isekai Douraku ni Akitara                                                                                            | TV     | True         | True       | False             | True       | True       |
| 220286     | 65548  | FUNtasic Precure!                                                                                                    | TV     | True         | True       | False             | True       | True       |
| 220422     | 65584  | Mob-gao Reijou: Otomege Sekai no Akuyaku Reijou ni Tensei Shita noni Doushite Kou Natta                              | TV     | True         | True       | False             | True       | True       |
