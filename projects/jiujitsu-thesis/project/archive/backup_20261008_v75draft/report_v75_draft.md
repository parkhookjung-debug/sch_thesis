# v75: 다리 얽힘(leg entanglement) 유튜브 영상 수집 결과

작성: 2026-10-07 · 코드 `tools/two_athlete/heel_youtube_collect_v75.py` · 출력 `data/derived/two_athlete/heel_youtube_collect_v75/`

연구 주제: 단일 카메라 주짓수 다리 얽힘 장면에서 기성 포즈 추정(RTMO→RTMW)의 무릎·발목 위치 오차와 선수 소유권(어느 선수의 관절인가) 오류를 가림 수준별로 평가. 힐훅은 하위 조건, 비관절기 그래플링은 비교군.

## 실제 수집 수치

| 항목 | 값 |
| --- | ---: |
| 검색 질의 수 | 116 |
| 성공한 검색 | 116 |
| 검색 결과 총 건수(중복 포함) | 5,810 |
| 고유 영상 ID | 4,326 |
| 기존(v49/v73 등) 목록과 겹쳐 제외 | 757 |
| 새 영상 ID | 3,569 |
| 제목·설명 기준 관련 후보(새 ID) | 2,751 |
| └ 다리 얽힘/하체 관절기 후보 | 1,771 |
| └ 비교군(비관절기 그래플링) 후보 | 980 |
| 관련 후보 총 길이(초) | 828,557 |
| 상세 메타데이터 확인 | 525 |
| 메타데이터 조회 실패 | 7 |
| CC 라이선스 표시 | 409 |
| CC 파일 다운로드 성공 | 61 |
| └ 다리 얽힘 | 50 |
| └ 비교군 | 11 |
| 다운로드 용량(바이트) | 2,929,671,120 |
| 다운로드 총 길이(초) | 18399.1 |
| 다운로드 실패 | 9 |
| v73 미완료 재시도 | 9 |
| └ 성공 | 9 |
| └ 용량(바이트) | 880,272,734 |
| └ 길이(초) | 3863.1 |
| 총 용량 상한(바이트, 4 GiB) | 4,294,967,296 |
| 파일당 상한(바이트, 250 MiB) | 262,144,000 |
| 관련 후보 채널 수 | 1,216 |
| 중복/재업로드 의심 그룹 | 39 |
| 표시: 심판 있을 가능성(대회) | 980 |
| 표시: 배경 인물 가능성 | 1,378 |
| 표시: 편집/모음 영상 | 149 |
| 표시: 교습(시범) 영상 | 644 |
| 장면 직접 확인 | 0 |
| 사람 정답 | 0 |

검색 범주별 관련 후보 수(한 영상이 여러 범주에 들어갈 수 있음): heel_hook 498, sparring 471, competition 355, comparison 348, entry_escape 311, other_leglock 285, saddle 266, ashi_garami 253, fifty_fifty 178, outside_heel 86

## 규칙과 해석 주의

- 파일은 다운로드 시점 메타데이터가 Creative Commons인 영상만 받았다(720p 이하, 파일당 250 MiB, 총 4 GiB 상한). 그 외는 링크+메타데이터 후보로만 기록했다.
- 로그인·쿠키·연령/접근 제한 우회는 하지 않았다. 연령 제한·비공개 영상은 받지 않았다. 실패는 error.json으로 남겼다.
- 기존 결과(v49/v73 등)는 수정·삭제하지 않았다. v73 미완료 영상은 v73 폴더를 건드리지 않고 v75 폴더에 새로 받았다.
- 관련성·표시(심판/배경 인물/편집)는 제목·설명 키워드 기반 추정이다. 실제 두 선수·단일 카메라·다리 얽힘 여부는 아직 화면으로 확인하지 않았다.
- 중복 의심 그룹은 "A vs B" 이름 쌍이나 정규화한 제목이 같은 경우다. 다른 채널끼리 묶이면 재업로드 가능성이 높다. 같은 채널 그룹은 같은 이벤트/시리즈일 수 있다.
- 기존 ID 제외 목록: 2,317개 (data/ 아래 inventory·discovery·metadata JSON 443개 + docs/*.md 30개에서 추출).

## v73 gated 미완료 다운로드 재시도

| ID | v73 상태 | v75 결과 |
| --- | --- | --- |
| [2T5l9p_zysU](https://www.youtube.com/watch?v=2T5l9p_zysU) | Absent or oversized download (.part만 존재) | 성공 236 MB, 902초, 720p |
| [5po0qfYQ7zY](https://www.youtube.com/watch?v=5po0qfYQ7zY) | ERROR: unable to download video data: HTTP Error 403: Forbidden (.part만 존재) | 성공 72 MB, 279초, 720p |
| [CRMN6ohW8qo](https://www.youtube.com/watch?v=CRMN6ohW8qo) | Absent or oversized download (.part만 존재) | 성공 83 MB, 343초, 720p |
| [CaGuEzhiauc](https://www.youtube.com/watch?v=CaGuEzhiauc) | Absent or oversized download (.part만 존재) | 성공 65 MB, 246초, 720p |
| [F-2Cy-dvTIY](https://www.youtube.com/watch?v=F-2Cy-dvTIY) | Absent or oversized download (.part만 존재) | 성공 62 MB, 302초, 720p |
| [Gyg2TGQNY0g](https://www.youtube.com/watch?v=Gyg2TGQNY0g) | (download) Got error: HTTP Error 500: Internal Server Error (.part만 존재) | 성공 45 MB, 197초, 720p |
| [QjSnZoAgpsE](https://www.youtube.com/watch?v=QjSnZoAgpsE) | ERROR: unable to download video data: HTTP Error 403: Forbidden (.part만 존재) | 성공 63 MB, 224초, 720p |
| [U4vzlb_Ts7g](https://www.youtube.com/watch?v=U4vzlb_Ts7g) | Absent or oversized download (.part만 존재) | 성공 82 MB, 357초, 720p |
| [psKOQvm8_hg](https://www.youtube.com/watch?v=psKOQvm8_hg) | Absent or oversized download (.part만 존재) | 성공 172 MB, 1014초, 720p |

v73 원본 폴더의 .part 파일은 그대로 두었다. 재시도 파일은 `retry_v73_gated/<ID>/source.mp4`.

## 다운로드된 CC 파일

| 영상 | 채널 | 초 | 그룹 | 표시 |
| --- | --- | ---: | --- | --- |
| [Basic Half Guard Knee Cut Pass - BJJ DIberville MS](https://www.youtube.com/watch?v=U46-YGsYcqQ) | American Martial Art Academy | 41 | comparison | background_people_possible, very_short |
| [Match Analysis & Chill with  Ethan Crelinsten - BJJ Breakdown](https://www.youtube.com/watch?v=oaijurEszfQ) | Black Belt Breakdown | 1669 | comparison | referee_likely, background_people_possible, edited_or_compilation |
| [A Few X-Guard Options](https://www.youtube.com/watch?v=3mQFNEL-qRY) | Brandon Mccaghren | 41 | comparison | very_short |
| [GUARD RETENTION DRILL TO HAVE AN UNPASSABLE GUARD / COBRINHA BJJ](https://www.youtube.com/watch?v=FaLDZ7MdOU4) | Cobrinha Brazilian Jiu-Jitsu & Fitness | 564 | comparison | instructional_demo |
| [Brazilian Jiu Jitsu Jared Nathanson Copa Pacifica 2009 Finals](https://www.youtube.com/watch?v=g7IFW3OOsRY) | Jared Nathanson | 527 | comparison | referee_likely, background_people_possible |
| [Dushan Burle vs. Vikas Yadav / Ultimate Grappling Championship 1 / BJJ](https://www.youtube.com/watch?v=IPGq2gfE9Qg) | LockerRoom India | 69 | comparison | referee_likely, background_people_possible |
| [The Origins of Guard Pulling: With Chadi](https://www.youtube.com/watch?v=DZavNLu615U) | OG Fitness | 384 | comparison |  |
| [Double Leg 04 Counter Funk Roll](https://www.youtube.com/watch?v=dpXyf2zTrX0) | SJJ Wrestling | 223 | comparison | background_people_possible |
| [DQ'd for THIS "Legal" Submission?! 😱 (BJJ Rule Controversy)](https://www.youtube.com/watch?v=qY-Wm6OrbKU) | TAIPEI BJJ | 775 | comparison |  |
| [Mount Escapes Bridging Escape to Guard Recovery and Leite Half Guard](https://www.youtube.com/watch?v=14_2k4kYCzI) | Training Jiu Jitsu | 302 | comparison | background_people_possible, instructional_demo |
| [Andy Murasaki vs Lucas Protasio BJJ Match Breakdown](https://www.youtube.com/watch?v=B8ztiM1F3rU) | Varun Mehrotra | 1187 | comparison | referee_likely, background_people_possible, edited_or_compilation |
| [How to Start a Chainsaw - Leg Lock Technique](https://www.youtube.com/watch?v=ZBVYumQ4qc8) | Alabama Extension | 27 | leg_entanglement | instructional_demo, very_short |
| [Zoom Moments – Ep.5: Antastic Brilliance / The Precision Leg-Lock That](https://www.youtube.com/watch?v=Hz_6V_0QWHw) | Ancient Secrets  | 220 | leg_entanglement |  |
| [POV lead 6B really hard - a heel hook saved me](https://www.youtube.com/watch?v=qhEUnnEV4hI) | BetterEveryWeek | 713 | leg_entanglement |  |
| [1 Is Better Than None - NerdMerchShop 50/50 Box](https://www.youtube.com/watch?v=yPtRkKw-HLc) | Big Cat | 389 | leg_entanglement |  |
| [Ботов Павел - butterfly to ashi garami footlock (выход на ахилл из бат](https://www.youtube.com/watch?v=CQN742askkE) | Bjj Freaks | 171 | leg_entanglement |  |
| [Эльдар Сайидов - выход на 4/11(footlocks) (новый видео-курс на сайте B](https://www.youtube.com/watch?v=LIi5uG-tuzA) | Bjj Freaks | 59 | leg_entanglement | very_short |
| [Макс Недощак - выход на ахилл дальней ноги из 4/11 (смотри подробнее н](https://www.youtube.com/watch?v=cNqBNFjko6E) | Bjj Freaks | 131 | leg_entanglement |  |
| [Артур Устарханов (Artur Ustarkhanov) - footlock from De La Riva](https://www.youtube.com/watch?v=yHrFgv922Qc) | Bjj Freaks | 113 | leg_entanglement |  |
| [BRAVADO RUSSIAN  ROLLING KNEE BAR](https://www.youtube.com/watch?v=0fg7T1xRK2I) | Bravado Jiu Jitsu | 141 | leg_entanglement | background_people_possible |
| [Heel-Hook Paddle-Float Re-Entry Self-Rescue](https://www.youtube.com/watch?v=ilK60wepMqo) | Brian High | 18 | leg_entanglement | instructional_demo, very_short |
| [Imanari Entry / Big Tex with the Win 🥇](https://www.youtube.com/watch?v=Qwix5S7SDmg) | C-Town Throw Down  | 323 | leg_entanglement | background_people_possible, instructional_demo |
| [1921: To dethrone him...he invented THIS LEG LOCK](https://www.youtube.com/watch?v=sKt8BtY9Wso) | Chadi | 249 | leg_entanglement |  |
| [CRIPPLING & RARE leg locks of old Jujutsu](https://www.youtube.com/watch?v=AvqsiqcGpD4) | Chadi | 482 | leg_entanglement |  |
| [BJJ Open guard in the subway/devastating leg entanglement in Kosen Jud](https://www.youtube.com/watch?v=vmcjGXw_6qY) | Chadi | 664 | leg_entanglement | referee_likely, background_people_possible |
| [Judo leg locks VS Sambo leg locks](https://www.youtube.com/watch?v=X1LOiRVfxrY) | Chadi | 516 | leg_entanglement | referee_likely, background_people_possible |
| [Hydraulic 50/50 System](https://www.youtube.com/watch?v=OdonP6RtxdY) | Crown Doors, LLC | 181 | leg_entanglement | instructional_demo |
| [Rolling after 40 at 41 Part 10 Ali/Inoki Spin Around kneebar #2](https://www.youtube.com/watch?v=z-OJZ_JpOsU) | DanTheWolfman | 270 | leg_entanglement | background_people_possible, edited_or_compilation |
| [Learn Jiu-jitsu & Catch Wrestling #34 Kneebar & Half Boston Crab Top O](https://www.youtube.com/watch?v=Q0qJt_joIog) | DanTheWolfman | 275 | leg_entanglement | referee_likely, background_people_possible |
| [BEAT HIGHER RANKS! 3 Leglocks Crazy Catch Wrestling YOU DON'T KNOW Hal](https://www.youtube.com/watch?v=AVj485qhWj4) | DanTheWolfman | 493 | leg_entanglement |  |
| [Learn Jiu-jitsu & Catch Wrestling #19 Mount Leglocks Hunchback Leg Spr](https://www.youtube.com/watch?v=ikfK6rrWpk4) | DanTheWolfman | 99 | leg_entanglement |  |
| [How Mir tapped Brock with a kneebar](https://www.youtube.com/watch?v=8CwXKe92Ul4) | Devi Pāduka | 309 | leg_entanglement |  |
| [Heel Hooks: The Secret to Smooth, Stable Movement / Technique Tuesday](https://www.youtube.com/watch?v=RDcUcFmwL8c) | FatOldClimber | 281 | leg_entanglement | instructional_demo |
| [X Guard to Backside 50/50 to Cross Ashi #leglocks #bjjtechnique](https://www.youtube.com/watch?v=XI_KrY7Yg4Q) | Flow Theory Grappling | 28 | leg_entanglement | referee_likely, background_people_possible, instructional_demo, very_short |
| [K Guard to Backside 50/50 When Partner Pulls Out of Upper Body Submiss](https://www.youtube.com/watch?v=cF9QmB-hvPM) | Flow Theory Grappling | 50 | leg_entanglement | instructional_demo, very_short |
| [Single Leg X Sweep - Brazilian Jiu-Jitsu](https://www.youtube.com/watch?v=zbA_YoYlz4o) | Ichimichael | 224 | leg_entanglement | referee_likely, background_people_possible |
| [Tekken 8 Quick tips: How to Reverse King's Figure Four Leg Lock Everyt](https://www.youtube.com/watch?v=3Br3gMtd8A4) | Inca | 69 | leg_entanglement | instructional_demo |
| [22.11.2022 1º Round Specific sparring Ashi-garami Jiu-jitsu FLOW SJC](https://www.youtube.com/watch?v=cfThpFjnhBw) | JiuJitsuCampSJC | 615 | leg_entanglement | background_people_possible |
| [25.10.2022 1º Round positional sparring Ashi-Garami Jiu-jitsu FLOW SJC](https://www.youtube.com/watch?v=FA5_pJGBDRo) | JiuJitsuCampSJC | 613 | leg_entanglement | background_people_possible |
| [X Guard Pass to Arm Bar Finish - Jiu Jitsu Techniques](https://www.youtube.com/watch?v=1utc45rMi4I) | Kime Karate | 250 | leg_entanglement | referee_likely, background_people_possible, instructional_demo |
| [Learn the leg lock from a master of grappling](https://www.youtube.com/watch?v=HBhyDBN4D9Y) | Martial lab | 584 | leg_entanglement |  |
| [REAP YAPMADAN LEG LOCK’TAN SIRTA GEÇİŞ / BACK TAKE DETAYLARI](https://www.youtube.com/watch?v=jIJbFpELJeg) | Meteor JiuJitsu Ankara | 226 | leg_entanglement |  |
| [(2019.11.23) Tomoyuki 'passport' Hashimoto BJJ Seminar Rolling part.1](https://www.youtube.com/watch?v=9QPNrdeia6s) | PLUTO BJJ | 605 | leg_entanglement | referee_likely, background_people_possible |
| [Tomoyuki 'passport' Hashimoto BJJ Seminar Rolling part.3](https://www.youtube.com/watch?v=BqHWp_lSCvA) | PLUTO BJJ | 204 | leg_entanglement | referee_likely, background_people_possible |
| [Finalização leg lock](https://www.youtube.com/watch?v=krjc-ric8mc) | Selvagem Jiu Jitsu | 60 | leg_entanglement | referee_likely, background_people_possible |
| [Leg Lock Branch Transfer // Chapters in Description](https://www.youtube.com/watch?v=LuVSarY8zNk) | Swamp Yogi | 663 | leg_entanglement |  |
| [BJJ - X Guard Bottom - Back Take](https://www.youtube.com/watch?v=b4qBdRxPV_U) | The Fight Coach | 64 | leg_entanglement | referee_likely, background_people_possible |
| [ESG - Top Rock (Leg Lock)](https://www.youtube.com/watch?v=jKjqG8LIcmw) | The Fight Coach | 27 | leg_entanglement | background_people_possible, very_short |
| [(BJJ) X Guard Passing (2016)](https://www.youtube.com/watch?v=XZFi8Vw5m2U) | The Fight Coach | 82 | leg_entanglement | referee_likely, background_people_possible |
| [HEELHOOK ESTÁ LIBERADO EM EVENTO DE KIMONO - WHO'S NUMBER ONE (FLOGRAP](https://www.youtube.com/watch?v=kWNQlwrTbMU) | Tullius Demosthenis | 323 | leg_entanglement | background_people_possible |
| [Surpreenda o adversário com um arm lock da guarda 50/50 / Tullius Demo](https://www.youtube.com/watch?v=rFq51WxmNqI) | Tullius Demosthenis | 39 | leg_entanglement | background_people_possible, very_short |
| [LEG LOCK DA MEIA GUARDA NO JIU-JITSU - (LEGENDADO)](https://www.youtube.com/watch?v=D2-4gsuLkfQ) | Tullius Demosthenis | 80 | leg_entanglement | background_people_possible |
| [Heel Hook from under Overhang / Пятка из-под Нависания](https://www.youtube.com/watch?v=rANgsGLppc4) | VMAtm | 45 | leg_entanglement | background_people_possible, very_short |
| [Пятка для Топа, 6B+ / Heelhook for Top, V4+](https://www.youtube.com/watch?v=Nvcbx-ihHcA) | VMAtm | 33 | leg_entanglement | background_people_possible, very_short |
| [Элегантный Старт Пяткой / Stylish Heelhook Start](https://www.youtube.com/watch?v=fNY76BsbU8U) | VMAtm | 35 | leg_entanglement | background_people_possible, very_short |
| [Пятка и Скрутки, 6C / Heelhook & Twists, V5](https://www.youtube.com/watch?v=xjWNFylfBh8) | VMAtm | 55 | leg_entanglement | background_people_possible, very_short |
| [SHAKEWELL LEGLOCK INSTRUMENTAL (REPROD. YUNG GLACE)](https://www.youtube.com/watch?v=vKUiWGCl5Is) | YUNG GLACE | 129 | leg_entanglement |  |
| [Leg Lock, Contact, Explosion, Drills / Perfecting Technique With iKiCK](https://www.youtube.com/watch?v=WjEGw0uTeNY) | iKick Professional Virtual Training | 697 | leg_entanglement | instructional_demo |
| [Catch Wrestling Can Opener to 2 on 2 Knee Bend to Toe Press & Heel Twi](https://www.youtube.com/watch?v=_SK3ky3OaFc) | momor | 47 | leg_entanglement | referee_likely, background_people_possible, very_short |
| [고난도에서 '힐훅'을 잘하면 등반이 쉬워진다!/암벽등반기술/클라이밍(climbing)김용기](https://www.youtube.com/watch?v=AtSTMTNaC7Q) | 김용기의클라이밍세상 | 575 | leg_entanglement | instructional_demo |
| [실전지도 KNEE BAR](https://www.youtube.com/watch?v=LTW5Z1JdBBo) | 심관장 | 74 | leg_entanglement | background_people_possible |

## 중복/재업로드 의심 그룹

- `vs:belt/belt` (10개, 채널 9개 — 다른 채널 간: 재업로드 의심): [nzPfyEpxl_s](https://www.youtube.com/watch?v=nzPfyEpxl_s), [LrCQARg_J3U](https://www.youtube.com/watch?v=LrCQARg_J3U), [4h95XO27svU](https://www.youtube.com/watch?v=4h95XO27svU), [Uw9Q8YLynKk](https://www.youtube.com/watch?v=Uw9Q8YLynKk), [R1gMx3BFid4](https://www.youtube.com/watch?v=R1gMx3BFid4), [azjEwsAACsk](https://www.youtube.com/watch?v=azjEwsAACsk), [cjhNHvv-Wfo](https://www.youtube.com/watch?v=cjhNHvv-Wfo), [KQD1N6KRuEg](https://www.youtube.com/watch?v=KQD1N6KRuEg), [H7KTft6mVxw](https://www.youtube.com/watch?v=H7KTft6mVxw), [UOIHA5dFIOc](https://www.youtube.com/watch?v=UOIHA5dFIOc)
- `title:` (6개, 채널 5개 — 다른 채널 간: 재업로드 의심): [_dn54aYTLag](https://www.youtube.com/watch?v=_dn54aYTLag), [hbOf71kDaCk](https://www.youtube.com/watch?v=hbOf71kDaCk), [NlAu7aKqgGQ](https://www.youtube.com/watch?v=NlAu7aKqgGQ), [KyE_UWGNmk4](https://www.youtube.com/watch?v=KyE_UWGNmk4), [2yVXCjwU8rU](https://www.youtube.com/watch?v=2yVXCjwU8rU), [9GJEDvCrLOE](https://www.youtube.com/watch?v=9GJEDvCrLOE)
- `title:straightanklelock` (5개, 채널 4개 — 다른 채널 간: 재업로드 의심): [rubZfLVAgKU](https://www.youtube.com/watch?v=rubZfLVAgKU), [PsyAVXfRhyY](https://www.youtube.com/watch?v=PsyAVXfRhyY), [Fp4pb1LrGL8](https://www.youtube.com/watch?v=Fp4pb1LrGL8), [umSMZrWDIWM](https://www.youtube.com/watch?v=umSMZrWDIWM), [rXhe0WnNiiI](https://www.youtube.com/watch?v=rXhe0WnNiiI)
- `vs:from/guard` (5개, 채널 5개 — 다른 채널 간: 재업로드 의심): [JyOJ19N1V6M](https://www.youtube.com/watch?v=JyOJ19N1V6M), [n1ZBEJmqD4A](https://www.youtube.com/watch?v=n1ZBEJmqD4A), [HuCm7suez9g](https://www.youtube.com/watch?v=HuCm7suez9g), [9GURgfV0_Kg](https://www.youtube.com/watch?v=9GURgfV0_Kg), [CsYLOfcE9Is](https://www.youtube.com/watch?v=CsYLOfcE9Is)
- `vs:bjj/girl` (5개, 채널 1개): [tS03B0CBxCg](https://www.youtube.com/watch?v=tS03B0CBxCg), [OSkRsPXdX_4](https://www.youtube.com/watch?v=OSkRsPXdX_4), [BdG3ON9ilN8](https://www.youtube.com/watch?v=BdG3ON9ilN8), [9pQR1Qs2XQY](https://www.youtube.com/watch?v=9pQR1Qs2XQY), [PByqJkxx38g](https://www.youtube.com/watch?v=PByqJkxx38g)
- `title:theheelhooktheoutsideashibreak` (4개, 채널 4개 — 다른 채널 간: 재업로드 의심): [J0Ced6EsGi4](https://www.youtube.com/watch?v=J0Ced6EsGi4), [pLJZISpIyrA](https://www.youtube.com/watch?v=pLJZISpIyrA), [Iif98QbSkPM](https://www.youtube.com/watch?v=Iif98QbSkPM), [_9WX5QJGMlU](https://www.youtube.com/watch?v=_9WX5QJGMlU)
- `title:k` (4개, 채널 1개): [D1p78OUzpO8](https://www.youtube.com/watch?v=D1p78OUzpO8), [LrdMoB1rPTk](https://www.youtube.com/watch?v=LrdMoB1rPTk), [LlDY4Yx0LUI](https://www.youtube.com/watch?v=LlDY4Yx0LUI), [6aGgAUGY0i8](https://www.youtube.com/watch?v=6aGgAUGY0i8)
- `title:mountescapetoheelhook` (3개, 채널 3개 — 다른 채널 간: 재업로드 의심): [Azv8wU3vSnc](https://www.youtube.com/watch?v=Azv8wU3vSnc), [U7Qn_YRTb7w](https://www.youtube.com/watch?v=U7Qn_YRTb7w), [ePb_whP6b6E](https://www.youtube.com/watch?v=ePb_whP6b6E)
- `vs:guard/leg` (3개, 채널 3개 — 다른 채널 간: 재업로드 의심): [00SYCP4q2TQ](https://www.youtube.com/watch?v=00SYCP4q2TQ), [C7TO2e5O3xs](https://www.youtube.com/watch?v=C7TO2e5O3xs), [2GYGb2NPdhc](https://www.youtube.com/watch?v=2GYGb2NPdhc)
- `title:imanarirollheelhook` (3개, 채널 3개 — 다른 채널 간: 재업로드 의심): [cY2mW80vzk4](https://www.youtube.com/watch?v=cY2mW80vzk4), [nnQgi6ZUuyE](https://www.youtube.com/watch?v=nnQgi6ZUuyE), [KL-X_CQKfck](https://www.youtube.com/watch?v=KL-X_CQKfck)
- `title:theestimalock` (3개, 채널 2개 — 다른 채널 간: 재업로드 의심): [TgBkxZJa96g](https://www.youtube.com/watch?v=TgBkxZJa96g), [Bvhe_QSonIs](https://www.youtube.com/watch?v=Bvhe_QSonIs), [pw7Ixjg9gv0](https://www.youtube.com/watch?v=pw7Ixjg9gv0)
- `title:californiasubmissionseries13womensbeginnersmatch` (3개, 채널 1개): [aKqkiz1JZeM](https://www.youtube.com/watch?v=aKqkiz1JZeM), [1HWZ2q9al5Q](https://www.youtube.com/watch?v=1HWZ2q9al5Q), [b4OkVR0X_h0](https://www.youtube.com/watch?v=b4OkVR0X_h0)
- `title:brownbeltsibjjfnogipanny092917nygirlsgrapplingwomenwrestling` (2개, 채널 1개): [MgZftrCHfbA](https://www.youtube.com/watch?v=MgZftrCHfbA), [aVMABRHxS-8](https://www.youtube.com/watch?v=aVMABRHxS-8)
- `title:heelhooknaga` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [9qaHNpx6tEU](https://www.youtube.com/watch?v=9qaHNpx6tEU), [1DZC5a3hIFk](https://www.youtube.com/watch?v=1DZC5a3hIFk)
- `vs:control/heelhook` (2개, 채널 1개): [BXU1QMcn100](https://www.youtube.com/watch?v=BXU1QMcn100), [QmpdGatEEZQ](https://www.youtube.com/watch?v=QmpdGatEEZQ)
- `vs:entry/leg` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [K52mTUOVR-0](https://www.youtube.com/watch?v=K52mTUOVR-0), [x09S8bjugaU](https://www.youtube.com/watch?v=x09S8bjugaU)
- `title:ashigarami` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [yTLHYSSNy_w](https://www.youtube.com/watch?v=yTLHYSSNy_w), [fYG27IDrZPg](https://www.youtube.com/watch?v=fYG27IDrZPg)
- `vs:garami/leg` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [cHjSimUDoP4](https://www.youtube.com/watch?v=cHjSimUDoP4), [MqBx-xIIx3Q](https://www.youtube.com/watch?v=MqBx-xIIx3Q)
- `vs:leg/lock` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [mPTNHRE0Xzo](https://www.youtube.com/watch?v=mPTNHRE0Xzo), [-kxUZK5oHO4](https://www.youtube.com/watch?v=-kxUZK5oHO4)
- `title:ashigaramiescapedrillbrazilianjiujitsuvlogbjjjiujitsu` (2개, 채널 1개): [SqhXQC5Sxys](https://www.youtube.com/watch?v=SqhXQC5Sxys), [w_JHCt0mmzA](https://www.youtube.com/watch?v=w_JHCt0mmzA)
- `vs:guard/reverse` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [QR_mF1mABiw](https://www.youtube.com/watch?v=QR_mF1mABiw), [OHeJpow91Kc](https://www.youtube.com/watch?v=OHeJpow91Kc)
- `title:saddleescape` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [o9KrHP6_fHU](https://www.youtube.com/watch?v=o9KrHP6_fHU), [BVRBIH2q8uo](https://www.youtube.com/watch?v=BVRBIH2q8uo)
- `title:thefalsereapsystematicsaddleentry` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [y6uCyMtMJqY](https://www.youtube.com/watch?v=y6uCyMtMJqY), [9DzRUje_fSU](https://www.youtube.com/watch?v=9DzRUje_fSU)
- `title:5050guardescape` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [N788pucsg4Q](https://www.youtube.com/watch?v=N788pucsg4Q), [1XIQHtfgkaQ](https://www.youtube.com/watch?v=1XIQHtfgkaQ)
- `title:jiujitsutechniquesescapefrom5050guardandpass` (2개, 채널 1개): [17Dedf60AC0](https://www.youtube.com/watch?v=17Dedf60AC0), [vKMHZYykQsI](https://www.youtube.com/watch?v=vKMHZYykQsI)
- `title:5050escape` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [h7r9YLe6rjE](https://www.youtube.com/watch?v=h7r9YLe6rjE), [ijXcqcbHS1c](https://www.youtube.com/watch?v=ijXcqcbHS1c)
- `vs:leg/sweep` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [OW2b79AqQUc](https://www.youtube.com/watch?v=OW2b79AqQUc), [zbA_YoYlz4o](https://www.youtube.com/watch?v=zbA_YoYlz4o)
- `title:toehold` (2개, 채널 1개): [KZb4O-U52xA](https://www.youtube.com/watch?v=KZb4O-U52xA), [wai9PzVuWQU](https://www.youtube.com/watch?v=wai9PzVuWQU)
- `title:estimalock` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [sj7l45EK3QE](https://www.youtube.com/watch?v=sj7l45EK3QE), [APRe0UuMTvM](https://www.youtube.com/watch?v=APRe0UuMTvM)
- `vs:bruno/part` (2개, 채널 1개): [-TGnoEUWo_I](https://www.youtube.com/watch?v=-TGnoEUWo_I), [ziKB7Wkf5Eo](https://www.youtube.com/watch?v=ziKB7Wkf5Eo)
- `title:womensnogigrapplingsamanthathevalkyrievalkenhausextremegrapp` (2개, 채널 1개): [J9eTwyU7yPU](https://www.youtube.com/watch?v=J9eTwyU7yPU), [9ui-KJUe8BU](https://www.youtube.com/watch?v=9ui-KJUe8BU)
- `title:rollnogijiujitsuclass` (2개, 채널 1개): [kiE0YC61WJg](https://www.youtube.com/watch?v=kiE0YC61WJg), [f1Q8_cDnT24](https://www.youtube.com/watch?v=f1Q8_cDnT24)
- `title:treinojiujitsusemkimono` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [fYJl-UUlhA8](https://www.youtube.com/watch?v=fYJl-UUlhA8), [npOjZKIOyxw](https://www.youtube.com/watch?v=npOjZKIOyxw)
- `title:sgaa노기프로무제한급홍박사홍선호5050힐훅승리주짓수노기노기주짓수` (2개, 채널 1개): [OwaAO9tXCfk](https://www.youtube.com/watch?v=OwaAO9tXCfk), [rFuX-HP6Y0A](https://www.youtube.com/watch?v=rFuX-HP6Y0A)
- `title:thirdbjjtournamentwhitebelt170lb2023grapplingindustriesgimat` (2개, 채널 1개): [yhPE3i5mzp4](https://www.youtube.com/watch?v=yhPE3i5mzp4), [2qiT3I4iVOY](https://www.youtube.com/watch?v=2qiT3I4iVOY)
- `vs:buchecha/gracie` (2개, 채널 2개 — 다른 채널 간: 재업로드 의심): [_L-Ni7bFAHg](https://www.youtube.com/watch?v=_L-Ni7bFAHg), [wtmMgOMh38c](https://www.youtube.com/watch?v=wtmMgOMh38c)
- `vs:chanda/sourya` (2개, 채널 1개): [w3e1jg57NOE](https://www.youtube.com/watch?v=w3e1jg57NOE), [bnsv3p1nvuE](https://www.youtube.com/watch?v=bnsv3p1nvuE)
- `title:markpassi2012superegonogimatch` (2개, 채널 1개): [CXTE5jHIHbA](https://www.youtube.com/watch?v=CXTE5jHIHbA), [XnkLBpHLl_I](https://www.youtube.com/watch?v=XnkLBpHLl_I)
- `vs:adult/ver` (2개, 채널 1개): [UmsrgHUw_9U](https://www.youtube.com/watch?v=UmsrgHUw_9U), [nONZj9pu-Cs](https://www.youtube.com/watch?v=nONZj9pu-Cs)

## 관련 후보가 많은 채널(이벤트/시리즈 묶음 확인용)

- FloGrappling: 81
- BJJ Fanatics: 62
- ZombieProofBJJ: 60
- JiuJitsuCampSJC: 45
- DanTheWolfman: 37
- Everythingbjj: 36
- Bjj Freaks: 28
- Bernardo Faria BJJ Fanatics: 27
- Brandon Mccaghren: 20
- Absolute MMA St Kilda - Melbourne: 19
- Jordan Teaches Jiujitsu: 19
- Matrix Jiu Jitsu: 18
- Chewjitsu: 18
- House Of Glory Wrestling: 18
- BJJ4Breakfast: 16
- Stephan Kesting: 15
- スプラッシュ3分柔術テクニック　木部亮: 15
- RVV BJJ: 13
- The Grappling Academy: 13
- KD Grappling / Kieran Davern: 13
- Ursinho BJJ: 12
- Monument JiuJitsu: 12
- 홍박사노기교실: 12
- Cobrinha Brazilian Jiu-Jitsu & Fitness: 12
- shrymc: 12
- Black Dragon BJJ  / Cobra Kai Karate Dungannon: 11
- Brian Glick: 11
- Brandon Quick: 11
- Tarik BJJ: 11
- Energia Martial Arts: 11

## 다리 얽힘 후보 (전체 1771개 중 상위 250개; 전체는 `candidates_v75.csv`)

| # | 영상 | 채널 | 초 | 라이선스 | 파일 | 표시 | 후보 시점 |
| ---: | --- | --- | ---: | --- | --- | --- | --- |
| 1 | [How to Start a Chainsaw - Leg Lock Technique](https://www.youtube.com/watch?v=ZBVYumQ4qc8) | Alabama Extension | 27 | CC | 있음 | instructional_demo, very_short |  |
| 2 | [Zoom Moments – Ep.5: Antastic Brilliance / The Precision Leg-Lock That](https://www.youtube.com/watch?v=Hz_6V_0QWHw) | Ancient Secrets  | 220 | CC | 있음 |  |  |
| 3 | [POV lead 6B really hard - a heel hook saved me](https://www.youtube.com/watch?v=qhEUnnEV4hI) | BetterEveryWeek | 713 | CC | 있음 |  |  |
| 4 | [1 Is Better Than None - NerdMerchShop 50/50 Box](https://www.youtube.com/watch?v=yPtRkKw-HLc) | Big Cat | 389 | CC | 있음 |  |  |
| 5 | [Ботов Павел - butterfly to ashi garami footlock (выход на ахилл из бат](https://www.youtube.com/watch?v=CQN742askkE) | Bjj Freaks | 171 | CC | 있음 |  |  |
| 6 | [Эльдар Сайидов - выход на 4/11(footlocks) (новый видео-курс на сайте B](https://www.youtube.com/watch?v=LIi5uG-tuzA) | Bjj Freaks | 59 | CC | 있음 | very_short |  |
| 7 | [Макс Недощак - выход на ахилл дальней ноги из 4/11 (смотри подробнее н](https://www.youtube.com/watch?v=cNqBNFjko6E) | Bjj Freaks | 131 | CC | 있음 |  |  |
| 8 | [Артур Устарханов (Artur Ustarkhanov) - footlock from De La Riva](https://www.youtube.com/watch?v=yHrFgv922Qc) | Bjj Freaks | 113 | CC | 있음 |  |  |
| 9 | [BRAVADO RUSSIAN  ROLLING KNEE BAR](https://www.youtube.com/watch?v=0fg7T1xRK2I) | Bravado Jiu Jitsu | 141 | CC | 있음 | background_people_possible |  |
| 10 | [Heel-Hook Paddle-Float Re-Entry Self-Rescue](https://www.youtube.com/watch?v=ilK60wepMqo) | Brian High | 18 | CC | 있음 | instructional_demo, very_short |  |
| 11 | [Imanari Entry / Big Tex with the Win 🥇](https://www.youtube.com/watch?v=Qwix5S7SDmg) | C-Town Throw Down  | 323 | CC | 있음 | background_people_possible, instructional_demo |  |
| 12 | [1921: To dethrone him...he invented THIS LEG LOCK](https://www.youtube.com/watch?v=sKt8BtY9Wso) | Chadi | 249 | CC | 있음 |  |  |
| 13 | [CRIPPLING & RARE leg locks of old Jujutsu](https://www.youtube.com/watch?v=AvqsiqcGpD4) | Chadi | 482 | CC | 있음 |  |  |
| 14 | [BJJ Open guard in the subway/devastating leg entanglement in Kosen Jud](https://www.youtube.com/watch?v=vmcjGXw_6qY) | Chadi | 664 | CC | 있음 | referee_likely, background_people_possible |  |
| 15 | [Judo leg locks VS Sambo leg locks](https://www.youtube.com/watch?v=X1LOiRVfxrY) | Chadi | 516 | CC | 있음 | referee_likely, background_people_possible |  |
| 16 | [Hydraulic 50/50 System](https://www.youtube.com/watch?v=OdonP6RtxdY) | Crown Doors, LLC | 181 | CC | 있음 | instructional_demo |  |
| 17 | [Rolling after 40 at 41 Part 10 Ali/Inoki Spin Around kneebar #2](https://www.youtube.com/watch?v=z-OJZ_JpOsU) | DanTheWolfman | 270 | CC | 있음 | background_people_possible, edited_or_compilation |  |
| 18 | [Learn Jiu-jitsu & Catch Wrestling #34 Kneebar & Half Boston Crab Top O](https://www.youtube.com/watch?v=Q0qJt_joIog) | DanTheWolfman | 275 | CC | 있음 | referee_likely, background_people_possible |  |
| 19 | [BEAT HIGHER RANKS! 3 Leglocks Crazy Catch Wrestling YOU DON'T KNOW Hal](https://www.youtube.com/watch?v=AVj485qhWj4) | DanTheWolfman | 493 | CC | 있음 |  |  |
| 20 | [Learn Jiu-jitsu & Catch Wrestling #19 Mount Leglocks Hunchback Leg Spr](https://www.youtube.com/watch?v=ikfK6rrWpk4) | DanTheWolfman | 99 | CC | 있음 |  |  |
| 21 | [How Mir tapped Brock with a kneebar](https://www.youtube.com/watch?v=8CwXKe92Ul4) | Devi Pāduka | 309 | CC | 있음 |  |  |
| 22 | [Heel Hooks: The Secret to Smooth, Stable Movement / Technique Tuesday](https://www.youtube.com/watch?v=RDcUcFmwL8c) | FatOldClimber | 281 | CC | 있음 | instructional_demo |  |
| 23 | [X Guard to Backside 50/50 to Cross Ashi #leglocks #bjjtechnique](https://www.youtube.com/watch?v=XI_KrY7Yg4Q) | Flow Theory Grappling | 28 | CC | 있음 | referee_likely, background_people_possible, instructional_demo, very_short |  |
| 24 | [K Guard to Backside 50/50 When Partner Pulls Out of Upper Body Submiss](https://www.youtube.com/watch?v=cF9QmB-hvPM) | Flow Theory Grappling | 50 | CC | 있음 | instructional_demo, very_short |  |
| 25 | [Single Leg X Sweep - Brazilian Jiu-Jitsu](https://www.youtube.com/watch?v=zbA_YoYlz4o) | Ichimichael | 224 | CC | 있음 | referee_likely, background_people_possible |  |
| 26 | [Tekken 8 Quick tips: How to Reverse King's Figure Four Leg Lock Everyt](https://www.youtube.com/watch?v=3Br3gMtd8A4) | Inca | 69 | CC | 있음 | instructional_demo |  |
| 27 | [22.11.2022 1º Round Specific sparring Ashi-garami Jiu-jitsu FLOW SJC](https://www.youtube.com/watch?v=cfThpFjnhBw) | JiuJitsuCampSJC | 615 | CC | 있음 | background_people_possible |  |
| 28 | [25.10.2022 1º Round positional sparring Ashi-Garami Jiu-jitsu FLOW SJC](https://www.youtube.com/watch?v=FA5_pJGBDRo) | JiuJitsuCampSJC | 613 | CC | 있음 | background_people_possible |  |
| 29 | [X Guard Pass to Arm Bar Finish - Jiu Jitsu Techniques](https://www.youtube.com/watch?v=1utc45rMi4I) | Kime Karate | 250 | CC | 있음 | referee_likely, background_people_possible, instructional_demo |  |
| 30 | [Learn the leg lock from a master of grappling](https://www.youtube.com/watch?v=HBhyDBN4D9Y) | Martial lab | 584 | CC | 있음 |  |  |
| 31 | [REAP YAPMADAN LEG LOCK’TAN SIRTA GEÇİŞ / BACK TAKE DETAYLARI](https://www.youtube.com/watch?v=jIJbFpELJeg) | Meteor JiuJitsu Ankara | 226 | CC | 있음 |  | 0s Leg lock kaçınca back take; 95s Leg lock’tan back’e geçiş; 0:00 Leg lock kaçı |
| 32 | [(2019.11.23) Tomoyuki 'passport' Hashimoto BJJ Seminar Rolling part.1](https://www.youtube.com/watch?v=9QPNrdeia6s) | PLUTO BJJ | 605 | CC | 있음 | referee_likely, background_people_possible |  |
| 33 | [Tomoyuki 'passport' Hashimoto BJJ Seminar Rolling part.3](https://www.youtube.com/watch?v=BqHWp_lSCvA) | PLUTO BJJ | 204 | CC | 있음 | referee_likely, background_people_possible |  |
| 34 | [Finalização leg lock](https://www.youtube.com/watch?v=krjc-ric8mc) | Selvagem Jiu Jitsu | 60 | CC | 있음 | referee_likely, background_people_possible |  |
| 35 | [Leg Lock Branch Transfer // Chapters in Description](https://www.youtube.com/watch?v=LuVSarY8zNk) | Swamp Yogi | 663 | CC | 있음 |  |  |
| 36 | [BJJ - X Guard Bottom - Back Take](https://www.youtube.com/watch?v=b4qBdRxPV_U) | The Fight Coach | 64 | CC | 있음 | referee_likely, background_people_possible |  |
| 37 | [ESG - Top Rock (Leg Lock)](https://www.youtube.com/watch?v=jKjqG8LIcmw) | The Fight Coach | 27 | CC | 있음 | background_people_possible, very_short |  |
| 38 | [(BJJ) X Guard Passing (2016)](https://www.youtube.com/watch?v=XZFi8Vw5m2U) | The Fight Coach | 82 | CC | 있음 | referee_likely, background_people_possible |  |
| 39 | [HEELHOOK ESTÁ LIBERADO EM EVENTO DE KIMONO - WHO'S NUMBER ONE (FLOGRAP](https://www.youtube.com/watch?v=kWNQlwrTbMU) | Tullius Demosthenis | 323 | CC | 있음 | background_people_possible |  |
| 40 | [Surpreenda o adversário com um arm lock da guarda 50/50 / Tullius Demo](https://www.youtube.com/watch?v=rFq51WxmNqI) | Tullius Demosthenis | 39 | CC | 있음 | background_people_possible, very_short |  |
| 41 | [LEG LOCK DA MEIA GUARDA NO JIU-JITSU - (LEGENDADO)](https://www.youtube.com/watch?v=D2-4gsuLkfQ) | Tullius Demosthenis | 80 | CC | 있음 | background_people_possible |  |
| 42 | [Heel Hook from under Overhang / Пятка из-под Нависания](https://www.youtube.com/watch?v=rANgsGLppc4) | VMAtm | 45 | CC | 있음 | background_people_possible, very_short |  |
| 43 | [Пятка для Топа, 6B+ / Heelhook for Top, V4+](https://www.youtube.com/watch?v=Nvcbx-ihHcA) | VMAtm | 33 | CC | 있음 | background_people_possible, very_short |  |
| 44 | [Элегантный Старт Пяткой / Stylish Heelhook Start](https://www.youtube.com/watch?v=fNY76BsbU8U) | VMAtm | 35 | CC | 있음 | background_people_possible, very_short |  |
| 45 | [Пятка и Скрутки, 6C / Heelhook & Twists, V5](https://www.youtube.com/watch?v=xjWNFylfBh8) | VMAtm | 55 | CC | 있음 | background_people_possible, very_short |  |
| 46 | [SHAKEWELL LEGLOCK INSTRUMENTAL (REPROD. YUNG GLACE)](https://www.youtube.com/watch?v=vKUiWGCl5Is) | YUNG GLACE | 129 | CC | 있음 |  |  |
| 47 | [Leg Lock, Contact, Explosion, Drills / Perfecting Technique With iKiCK](https://www.youtube.com/watch?v=WjEGw0uTeNY) | iKick Professional Virtual Tra | 697 | CC | 있음 | instructional_demo |  |
| 48 | [Catch Wrestling Can Opener to 2 on 2 Knee Bend to Toe Press & Heel Twi](https://www.youtube.com/watch?v=_SK3ky3OaFc) | momor | 47 | CC | 있음 | referee_likely, background_people_possible, very_short |  |
| 49 | [고난도에서 '힐훅'을 잘하면 등반이 쉬워진다!/암벽등반기술/클라이밍(climbing)김용기](https://www.youtube.com/watch?v=AtSTMTNaC7Q) | 김용기의클라이밍세상 | 575 | CC | 있음 | instructional_demo |  |
| 50 | [실전지도 KNEE BAR](https://www.youtube.com/watch?v=LTW5Z1JdBBo) | 심관장 | 74 | CC | 있음 | background_people_possible |  |
| 51 | [РАМАЗАН  ШИХШАБЕКОВ - kneebar из черепахи](https://www.youtube.com/watch?v=MbV6ffVcRCc) | Bjj Freaks | 164 | CC | 링크 |  |  |
| 52 | [Севлан Джафаров - kneebar from X guard](https://www.youtube.com/watch?v=CsYLOfcE9Is) | Bjj Freaks | 165 | CC | 링크 | referee_likely, background_people_possible |  |
| 53 | [Макс Фомичев - Z half guard KNEE BAR](https://www.youtube.com/watch?v=NhxeMwdIpLY) | Bjj Freaks | 366 | CC | 링크 |  |  |
| 54 | [Guard slams & leg locks gone wrong: the problems with today's BJJ and ](https://www.youtube.com/watch?v=wg532wVSIoM) | Chadi | 528 | CC | 링크 |  |  |
| 55 | [Learn How to Beat 10th Planet Lockdown Half Guard 3 Passes & 2 Catch W](https://www.youtube.com/watch?v=XFROZC6JHzU) | DanTheWolfman | 560 | CC | 링크 | instructional_demo |  |
| 56 | [Guard Pass to 2 Unknown Leglocks to Top Wrist Lock Ude Garami Fast!](https://www.youtube.com/watch?v=WEcfY871PDM) | DanTheWolfman | 52 | CC | 링크 | very_short |  |
| 57 | [2 Different Aikido Wristlock Takedowns to Armbar,Rolling Schoolboy leg](https://www.youtube.com/watch?v=_dTe-1mzs0w) | DanTheWolfman | 208 | CC | 링크 | background_people_possible |  |
| 58 | [Rena answers question about leglock defense & Foot Stomps after Rizin ](https://www.youtube.com/watch?v=ziMWLqA5TVk) | DanTheWolfman | 141 | CC | 링크 | instructional_demo |  |
| 59 | [Live Knee on Belly Kneebar Escape Counter](https://www.youtube.com/watch?v=lq_0MNFlHGc) | DanTheWolfman | 12 | CC | 링크 | instructional_demo, very_short |  |
| 60 | [Sidemount Marcello Garcia Stiff Arm Escape to Reverse Toe Hold](https://www.youtube.com/watch?v=PLcql5F5ry4) | DanTheWolfman | 328 | CC | 링크 | instructional_demo |  |
| 61 | [Knee on Belly Live Goes after Seminar got Kneebar](https://www.youtube.com/watch?v=l9o_waul-hk) | DanTheWolfman | 102 | CC | 링크 | referee_likely, background_people_possible |  |
| 62 | [Rolling after 40 at 41 Part 9 Ali/Inoki Spin Around kneebar #1](https://www.youtube.com/watch?v=rxTbwSrsOzs) | DanTheWolfman | 444 | CC | 링크 | background_people_possible |  |
| 63 | [Playing   Kneebar,Peterson Roll to ThighMaster Crusher,Reverse Knee Ba](https://www.youtube.com/watch?v=3rTM5spKPWE) | DanTheWolfman | 323 | CC | 링크 | background_people_possible |  |
| 64 | [Learn Russian Cowboy Sambo Double Kneebar Catch Wrestling Jiu-jitsu #1](https://www.youtube.com/watch?v=o9a6Dmge5Gg) | DanTheWolfman | 307 | CC | 링크 |  |  |
| 65 | [Rolling after 40 at 41.75 w Little Rolly Polly Purple belt rds 1 & 2 C](https://www.youtube.com/watch?v=Sj_Fhx8_PmU) | DanTheWolfman | 775 | CC | 링크 | background_people_possible |  |
| 66 | [Jiu-jitsu Flow Rolling w Young Student, Plus Hiplock Counter to double](https://www.youtube.com/watch?v=CVJNMjoIEoA) | DanTheWolfman | 1146 | CC | 링크 | background_people_possible |  |
| 67 | [No Gi Agosto: Tres raspados desde Single Leg X](https://www.youtube.com/watch?v=SUYs0TvuG4I) | Edamcenterbjj | 67 | CC | 링크 | referee_likely, background_people_possible |  |
| 68 | [19.10.2022 1º Round positional sparring Ashi-garami Jiu-jitsu FLOW SJC](https://www.youtube.com/watch?v=imeSLFumknI) | JiuJitsuCampSJC | 307 | CC | 링크 | background_people_possible |  |
| 69 | [03.11.2022 1º Round Specific sparring Ashi-garami Jiu-jitsu FLOW SJC](https://www.youtube.com/watch?v=ZJnHfkQA4FY) | JiuJitsuCampSJC | 671 | CC | 링크 | background_people_possible |  |
| 70 | [11.10.2022 1º Round positional sparring Single leg X Jiu-jitsu FLOW SJ](https://www.youtube.com/watch?v=YEzpfJ5CzH4) | JiuJitsuCampSJC | 335 | CC | 링크 | referee_likely, background_people_possible |  |
| 71 | [Week 1 Straight Ankle Locks](https://www.youtube.com/watch?v=RQ2kW9IJhio) | Monument JiuJitsu | 239 | CC | 링크 | background_people_possible |  |
| 72 | [Buckwheat in a Leg Lock!](https://www.youtube.com/watch?v=k__8z50cB7Q) | Real Talk With Kate and Jen | 1283 | CC | 링크 |  |  |
| 73 | [Заклин Колена на Старте, Нависание / Starting Kneebar, Overhang](https://www.youtube.com/watch?v=hCFg_zBv6TA) | VMAtm | 45 | CC | 링크 | background_people_possible, very_short |  |
| 74 | [X guard sweep to foot lock / back take roll](https://www.youtube.com/watch?v=a3KMcRnIhjQ) | liveforbjj “Francio” andrea fr | 76 | CC | 링크 | referee_likely, background_people_possible |  |
| 75 | [Heel Hook from 50/50 Guard](https://www.youtube.com/watch?v=F2GXh6Eu7G8) | ATHLAS TRAINING TEAM | 199 | 표준 | 링크 |  |  |
| 76 | [Outside Heel Hook to Kneebar (Lachlan Giles)](https://www.youtube.com/watch?v=LKTWoStpUkA) | Absolute MMA St Kilda - Melbou | 327 | 표준 | 링크 |  |  |
| 77 | [Outside Heel Hook Mechanics with Dr Lachlan Giles](https://www.youtube.com/watch?v=2WGoiVMGvrQ) | Absolute MMA St Kilda - Melbou | 365 | 표준 | 링크 | instructional_demo |  |
| 78 | [6 recent developments in the leg entanglement game (Lachlan Giles)](https://www.youtube.com/watch?v=IdtOPAIRrjw) | Absolute MMA St Kilda - Melbou | 547 | 표준 | 링크 |  | 4s 6 recent developments in leg entanglemen; 134s Miyao entry to the leg entangl |
| 79 | [Paweł Jaworski - Heel Hook BJJ  - Pan Championship Final](https://www.youtube.com/watch?v=WVUSnh1FQu0) | Academia Gorila | 161 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 80 | [Halfguard to Ashi Garami ( ankle lock, toe hold or heel hook finish ) ](https://www.youtube.com/watch?v=omw1xNd4TI4) | Alberto Serrano BJJ | 146 | 표준 | 링크 | instructional_demo | 13s Half Guard to Ashi Garami; 81s From here you can either finish with an  |
| 81 | [Stop Getting Heel Hooked 30 seconds in to Training No Gi: Defending th](https://www.youtube.com/watch?v=PRYtWVkmTO8) | Alec Baulding | 844 | 표준 | 링크 |  | 0s Introduction to X Guard |
| 82 | [OH SNAP! Americana Shoulder Trap 2: with Knee Bar / Heel Hook](https://www.youtube.com/watch?v=CTI8QEKR4gY) | BJJ After Forty | 200 | 표준 | 링크 |  |  |
| 83 | [50/50 Backside Heel Hook by Helena Crevar](https://www.youtube.com/watch?v=970h9p1j3vI) | BJJ Fanatics | 152 | 표준 | 링크 |  |  |
| 84 | [2 Single Leg X Entry and Sweep by Marcelo Garcia](https://www.youtube.com/watch?v=y0C8vIeCrc0) | BJJ Fanatics | 179 | 표준 | 링크 | referee_likely, background_people_possible, instructional_demo |  |
| 85 | [GORDON RYAN Leg Lock Defense - Defending From A Knee](https://www.youtube.com/watch?v=sq9jW4ZZrU8) | BJJ Fanatics | 98 | 표준 | 링크 | instructional_demo |  |
| 86 | [Leg Locks for Beginners: 5 Concepts That Actually Make Sense](https://www.youtube.com/watch?v=AdHlNUtkAjI) | BJJ Study Hall | 400 | 표준 | 링크 | background_people_possible, instructional_demo | 153s 3: The entanglement goes both ways; 02:33 – #3: The entanglement goes both  |
| 87 | [3 Ways To Escape The Saddle - Drew Weatherhead Brazilian Jiu Jitsu](https://www.youtube.com/watch?v=Cu3cDBeOxsg) | Because Jitsu | 353 | 표준 | 링크 | background_people_possible, instructional_demo | 40s What is saddle; 92s Saddle position |
| 88 | [The Most Important Concepts From Single Leg X Guard by Kaynan Duarte](https://www.youtube.com/watch?v=BKX0OjWStzc) | Bernardo Faria BJJ Fanatics | 426 | 표준 | 링크 | referee_likely, background_people_possible, instructional_demo | 0s Introduction to single leg X; 37s Single leg X fundamentals |
| 89 | [How To Perfect Getting The Back From The Cross Ashi Garami](https://www.youtube.com/watch?v=OLwtJ_k2_eA) | Bernardo Faria BJJ Fanatics | 524 | 표준 | 링크 | instructional_demo |  |
| 90 | [Basic Foot Locks & Leg Attacks For BJJ White Belts (Beginners) by Warr](https://www.youtube.com/watch?v=Hlh2NRQ_EJQ) | Bernardo Faria BJJ Fanatics | 323 | 표준 | 링크 |  |  |
| 91 | [5x World Champion Diego Pato Teaches His Painful Leg Lock System](https://www.youtube.com/watch?v=IxljdaIIt0E) | Bernardo Faria BJJ Fanatics | 663 | 표준 | 링크 | instructional_demo | 0s Intro: meeting Diego Pato and the reputa; 72s Pato's core system: connecting  |
| 92 | [Brandon Mccaghren - Heel Hook from Double Outside Ashi - Brown Belt](https://www.youtube.com/watch?v=5LBLF5OYL4Y) | Brandon Mccaghren | 75 | 표준 | 링크 |  |  |
| 93 | [ASHI GARAMI ESCAPE - BJJ](https://www.youtube.com/watch?v=0g_ALDkfU2Q) | Brandon Mccaghren | 106 | 표준 | 링크 | instructional_demo |  |
| 94 | [Ashi Garami Leg Switch Drill](https://www.youtube.com/watch?v=rXV1RcI2z3M) | Brandon Quick | 100 | 표준 | 링크 | instructional_demo |  |
| 95 | [Counter Attacking Ashi](https://www.youtube.com/watch?v=art90z1suiw) | Brandon Quick | 287 | 표준 | 링크 |  |  |
| 96 | [Ashi Garami 101: Basic Mechanics and Drills for Leglocks (No Gi Jiu-Ji](https://www.youtube.com/watch?v=pYnp2_gJIoM) | Brian Glick | 330 | 표준 | 링크 | instructional_demo |  |
| 97 | [Grapplers Guide / Single Leg X Guard / Lachlan Giles](https://www.youtube.com/watch?v=00SYCP4q2TQ) | BudoVideo | 1761 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 98 | [Dangerous: Heel Hook Submission from the Bottom (Opponent is on the Kn](https://www.youtube.com/watch?v=creU1vqvlsc) | Caique - Gracie Brazilian Jiu  | 264 | 표준 | 링크 |  |  |
| 99 | [Intro to Leg Entanglements: Part 2- Finally Understand Jiu Jitsu Leg A](https://www.youtube.com/watch?v=5T0cXr2Rrdc) | Chad “The Dad” Myers | 501 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 100 | [K-Guard Entry Using The Choi-bar To Heel Hook With Eoghan O'Flanagan A](https://www.youtube.com/watch?v=lwXgksCDqiQ) | Charles Allan Price | 192 | 표준 | 링크 | referee_likely, background_people_possible, instructional_demo |  |
| 101 | [Aoki Lock To Outside Heel Hook Combo With Eoghan O'Flanagan](https://www.youtube.com/watch?v=2SZV5FfMLso) | Charles Allan Price | 117 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 102 | [High Percentage Honey Hole Entry in BJJ from Top Half Guard](https://www.youtube.com/watch?v=KKRPgVIFSlA) | Chewjitsu | 218 | 표준 | 링크 | instructional_demo |  |
| 103 | [Technique Of The Week: Inverted Heel Hook](https://www.youtube.com/watch?v=bIxXyc4CmLg) | ColoradoVictoryMMA | 87 | 표준 | 링크 | background_people_possible, instructional_demo |  |
| 104 | [Gordon Ryan - Inversion to Inside Heel Hook (Control Jiu-Jitsu Submiss](https://www.youtube.com/watch?v=chtDbrmYQo8) | Control Jiu JItsu | 61 | 표준 | 링크 |  |  |
| 105 | [Try And Only Heel Hook This Round!](https://www.youtube.com/watch?v=cKjEzanb5k0) | CountFilms | 327 | 표준 | 링크 |  |  |
| 106 | [The Only Half Guard Leg Lock Older Grapplers Need](https://www.youtube.com/watch?v=hj4QD6lGivo) | CrashAndFlowBJJ | 300 | 표준 | 링크 |  | 0s Leg locks for older grapplers |
| 107 | [Sneaky Heel Hook Counter to the Achilles Hold](https://www.youtube.com/watch?v=0CAjLFnMKFk) | David Avellan | 166 | 표준 | 링크 |  |  |
| 108 | [White Belt BJJ Male Absolute Nogi - Straight Ankle Lock turns opponent](https://www.youtube.com/watch?v=VDmsKRJnYSc) | David Lehfeldt | 440 | 표준 | 링크 | background_people_possible |  |
| 109 | [Backside 5050 Heel Hook / Jon Calestine](https://www.youtube.com/watch?v=JRI9RnpC2SE) | Digitsu | 322 | 표준 | 링크 |  |  |
| 110 | [John Danaher: Irimi Ashi Garami Counter](https://www.youtube.com/watch?v=cRXsNPAgVLU) | Dohn Janaher  | 29 | 표준 | 링크 | very_short |  |
| 111 | [Leg Lock Entry Flow Drill (Knee Slice 411 Sit Position)](https://www.youtube.com/watch?v=WUygesZ0cMY) | Elevate MMA Academy | 111 | 표준 | 링크 | instructional_demo |  |
| 112 | [Reverse X to 411](https://www.youtube.com/watch?v=DSWdnWAKy1o) | Energia Martial Arts | 371 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 113 | [X guard No-GI System / Enter, sweep, submit](https://www.youtube.com/watch?v=zNmrvurVcVE) | Energia Martial Arts | 857 | 표준 | 링크 | referee_likely, background_people_possible, instructional_demo | 139s Single leg X; 780s Leglock wizardry; 2:19 - Single leg X; 13:00 - Leglock w |
| 114 | [Guard Pull In BJJ No Gi Match To Sub 30 Second Heel Hook That Appears ](https://www.youtube.com/watch?v=zLJT0QAE-Zs) | Everythingbjj | 38 | 표준 | 링크 | referee_likely, background_people_possible, very_short |  |
| 115 | [Heel Hook Victory In Submission Only BJJ Competition April 2023](https://www.youtube.com/watch?v=sXQo2FJSFOM) | Everythingbjj | 406 | 표준 | 링크 |  | 347s Heel hook is set and guy wisely decides ; 05:47 Heel hook is set and guy wi |
| 116 | [Fast Straight Ankle Lock Quickly Ends No Gi BJJ Match](https://www.youtube.com/watch?v=GVwnRuiKk-Y) | Everythingbjj | 63 | 표준 | 링크 | referee_likely, background_people_possible | 36s Green is unmindful of his ankles as Red ; 00:36 Green is unmindful of his an |
| 117 | [POLARIS PRO! Reilly Bodycomb ankle lock against De La Riva](https://www.youtube.com/watch?v=HaKeGtY1cfc) | Evo BJJ | 87 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 118 | [QUICK SUBMISSION! Imanari Roll to Leg Lock](https://www.youtube.com/watch?v=rpRAVTv6_Lo) | Evo BJJ | 41 | 표준 | 링크 | background_people_possible, very_short |  |
| 119 | [Top 10 Leg Locks From ADCC](https://www.youtube.com/watch?v=tRUPqiD12vo) | FloGrappling | 399 | 표준 | 링크 | referee_likely, background_people_possible, edited_or_compilation | 50s Leg lock submission setup; 126s Taza rapid knee bar; 162s Leg entanglement t |
| 120 | [Finishing Mechanics for the Outside Heel Hook from Irimi Ashi Garami a](https://www.youtube.com/watch?v=tLcHN042w48) | Fox Den Martial Arts | 85 | 표준 | 링크 | instructional_demo |  |
| 121 | [BJJ: NoGi Berimbolo every Heel Hook](https://www.youtube.com/watch?v=PyIwVHDAVOQ) | Game Theory Jiu Jitsu | 854 | 표준 | 링크 | edited_or_compilation | 238s Example: Saddle; 481s Example: Outside Ashi; 3:58 - Example: Saddle; 8:01 - |
| 122 | [Heel Hook Breakdown](https://www.youtube.com/watch?v=XCJmclEkf8s) | Gracie Barra | 336 | 표준 | 링크 | edited_or_compilation | 0s Introduction: What is a Heel Hook?; 99s Mechanics of the Heel Hook; 143s Trad |
| 123 | [double seated leg pummel to rolling ashi outside sankaku heel hook, bj](https://www.youtube.com/watch?v=6XV3nnstVvk) | Grapple Box llc | 22 | 표준 | 링크 | background_people_possible, instructional_demo, very_short |  |
| 124 | [Ashi Garami Explained: The Control System Behind Modern No-Gi](https://www.youtube.com/watch?v=hhOOwMNfV-0) | Grappling Theory | 606 | 표준 | 링크 | instructional_demo | 23s What Is Ashi?; 00:23 What Is Ashi? |
| 125 | [Fast Leglock! 40 Sec. Inverted Heel Hook Timberlin Shanks Naga Austin ](https://www.youtube.com/watch?v=uK3f1HRGuYo) | GroundKing Jiujitsu | 73 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 126 | [7 Second Heel Hook](https://www.youtube.com/watch?v=tB31Y2jO9t0) | Heel Hooks | 20 | 표준 | 링크 | very_short |  |
| 127 | [50/50 Heel Hook](https://www.youtube.com/watch?v=kSyA9v0N4zw) | Hellfish Mixed Martial Arts | 267 | 표준 | 링크 |  |  |
| 128 | [Heel hook and toe hold options from the 411/saddle](https://www.youtube.com/watch?v=9g88zskrcho) | Holy Grail BJJ | 186 | 표준 | 링크 |  |  |
| 129 | [Reverse De La Riva off balance and 411 Leglock entry](https://www.youtube.com/watch?v=RBmzFqZAUEU) | Holy Grail BJJ | 112 | 표준 | 링크 | instructional_demo |  |
| 130 | [Straight ankles and Aoki lock from 411](https://www.youtube.com/watch?v=MKpmp9aq4y8) | Holy Grail BJJ | 161 | 표준 | 링크 |  |  |
| 131 | [Nasty heel hook in comp.](https://www.youtube.com/watch?v=dnNEVgDQ0is) | HoosierFightClub | 56 | 표준 | 링크 | very_short |  |
| 132 | [Easy Entry to Saddle (411, inside sankaku, cross ashi garami)](https://www.youtube.com/watch?v=HniaoFWTsmI) | Ilya's Jiu-Jitsu | 53 | 표준 | 링크 | instructional_demo, very_short |  |
| 133 | [HONEY STICK - Leg Lock Entry Concepts](https://www.youtube.com/watch?v=J-DuOHeFngY) | James Clingerman | 516 | 표준 | 링크 | instructional_demo |  |
| 134 | [Jams Partridge NOGI Grappling Heel Hook](https://www.youtube.com/watch?v=RQHdYRXdXzk) | James Partridge | 65 | 표준 | 링크 |  |  |
| 135 | [WORLD CHAMPION escape from heelhook - Berimbolo against saddle](https://www.youtube.com/watch?v=fbjnees7EnM) | Jeremy Skinner - Atomic Dojo | 245 | 표준 | 링크 | instructional_demo |  |
| 136 | [Gordon Ryan / CROSS ASHI ENTRIES](https://www.youtube.com/watch?v=v1Pxhbl9I-Q) | Jiu Jitsu Moves | 85 | 표준 | 링크 | instructional_demo |  |
| 137 | [EASY MOUNT ESCAPE TO HEEL HOOK](https://www.youtube.com/watch?v=GLS5Gc0Gq9o) | Johnny Jitsu | 68 | 표준 | 링크 | instructional_demo |  |
| 138 | [How to go from X-Guard to Saddle (cross ashi)](https://www.youtube.com/watch?v=HVc2CKdAfN0) | Johnny Jitsu | 120 | 표준 | 링크 | instructional_demo |  |
| 139 | [ASHI GARAMI ENTRY / BJJ TECHNIQUE / JIU JITSU TECHNIQUE](https://www.youtube.com/watch?v=m_UQEODkcCc) | Jones Martial Arts | 108 | 표준 | 링크 | background_people_possible, instructional_demo |  |
| 140 | [20 Entries to Ashi Garami](https://www.youtube.com/watch?v=e0TsWfEPnHk) | Justen Hamilton | 183 | 표준 | 링크 | instructional_demo |  |
| 141 | [Garry Tonon Outside Heel Hook Virtually Identical](https://www.youtube.com/watch?v=CzXuWYoi4yw) | Kimchitsu | 26 | 표준 | 링크 | very_short |  |
| 142 | [Beautiful Outside HeelHook by grappler JBurd at an AGF Tournament ( Am](https://www.youtube.com/watch?v=L6HcjPkgVa8) | LegLock Assassins | 18 | 표준 | 링크 | referee_likely, background_people_possible, very_short |  |
| 143 | [Nathan Leverton - 50/50 Guard Inside Heelhook Leglock Submission](https://www.youtube.com/watch?v=ethhr13-SxA) | LeicesterMMA | 136 | 표준 | 링크 |  |  |
| 144 | [Leg Locks for Dummies - Part 1](https://www.youtube.com/watch?v=1xAFbNGMoa8) | Less Impressed More Involved B | 542 | 표준 | 링크 | edited_or_compilation | 66s 4:15: Ashi Garami; 1:06-4:15: Ashi Garami |
| 145 | [A Guide To The Main Leglock Positions: Ashi Garami, Saddle, Leg Knot, ](https://www.youtube.com/watch?v=xWrEk9MbvUc) | MMA Leech | 804 | 표준 | 링크 |  | 0s Introduction to leg locks; 77s Ashi garami fundamentals; 297s Outside ashi ga |
| 146 | [Single Leg X-Guard Sweeps & Options](https://www.youtube.com/watch?v=KjYuOdMKZfs) | MMA Leech | 233 | 표준 | 링크 |  |  |
| 147 | [Cross Ashi Garami / Inside Sankaku Study - Danaher Death Squad](https://www.youtube.com/watch?v=3r5ofkUYwyE) | MMA Leech | 595 | 표준 | 링크 |  |  |
| 148 | [Don't be afraid of leglocks: Learn how to boot and heel slip](https://www.youtube.com/watch?v=AjJEKf6Icro) | Mads H. BJJ | 317 | 표준 | 링크 | instructional_demo |  |
| 149 | [How to escape the inverted heel hook or 50/50 heel hook.](https://www.youtube.com/watch?v=74jeLukCkRY) | Mastermind Martial Arts | 301 | 표준 | 링크 | instructional_demo |  |
| 150 | [Leg Locks from the bottom](https://www.youtube.com/watch?v=x0ENzHJa52s) | Meerkatsu's BJJ Videos | 150 | 표준 | 링크 | background_people_possible | 0s De la Riva X-guard to corkscrew foot loc; 23s Lasso spider guard to omoplata  |
| 151 | [K-guard inside heel hook from full guard](https://www.youtube.com/watch?v=bPvdyZYHXz8) | Mikhail Oza | 181 | 표준 | 링크 | background_people_possible |  |
| 152 | [Inside Ashi Garami Heel Hook #890](https://www.youtube.com/watch?v=FfkVEt5YHbY) | Modesto Judo Club | 59 | 표준 | 링크 | very_short |  |
| 153 | [Mr  Heel Hook Match 1 at Grappling Industries April 23, 2022 Masters A](https://www.youtube.com/watch?v=T-oYnJT__ZU) | Mr. Heel Hook | 61 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 154 | [Ashi Garami Counter into Saddle.](https://www.youtube.com/watch?v=zXeMxV_3a50) | Mr. Heel Hook | 85 | 표준 | 링크 |  |  |
| 155 | [Top 5 Leg Lock Finishes In ONE Championship](https://www.youtube.com/watch?v=pNU0iaVb69M) | ONE Championship | 228 | 표준 | 링크 | referee_likely, background_people_possible, edited_or_compilation | 131s HASAKAZU IMANARI VS KEVIN BELINGON; 165s MASAKAZU IMANARI VS KEVIN BELINGON |
| 156 | [Imanari With The IMANARI ROLL ➡️ HEEL HOOK Finish 🔥](https://www.youtube.com/watch?v=awh3cUUXnq0) | ONE Championship | 32 | 표준 | 링크 | background_people_possible, very_short |  |
| 157 | [How to Improve Your Leg Locks BIG TIME using these games! (Cross Ashi)](https://www.youtube.com/watch?v=ttR9MMJlOkg) | On Guard BJJ Online | 138 | 표준 | 링크 | background_people_possible, instructional_demo |  |
| 158 | [Heel Hook - Kayak Rescue](https://www.youtube.com/watch?v=j-zpJQeiaNc) | Paddling.com | 287 | 표준 | 링크 |  | 33s The heel hook technique |
| 159 | [The NoGi Minute: Terminology of Ashi Garami & Leg Locks](https://www.youtube.com/watch?v=fkl93-NakrI) | Patrick Donabedian BJJ | 79 | 표준 | 링크 | background_people_possible |  |
| 160 | [Escaping the straight ankle lock (3 Ways) - Phenom BJJ](https://www.youtube.com/watch?v=h7M_5p8rqek) | Phenom Jiu Jitsu | 228 | 표준 | 링크 |  | 167s Wedge back take from SLX; 2:47 Wedge back take from SLX |
| 161 | [Hudson Valley BJJ Coach Shows 4 Secondary Attacks From Ashi Garami](https://www.youtube.com/watch?v=UUH-jZ5g_S0) | Precision Boxing & MMA | 287 | 표준 | 링크 |  |  |
| 162 | [A Leg Lock Study - Garry Tonon vs Masakazu Imanari Polaris](https://www.youtube.com/watch?v=O-Juh8pcoKc) | RVV BJJ | 387 | 표준 | 링크 | referee_likely, background_people_possible | 25s Countering the leg locks; 271s Escaping Imanari's defense |
| 163 | [Heel hook technique from guard (top) - over/under, 50/50, inverted flo](https://www.youtube.com/watch?v=zT4xv_5Pu8M) | Revolution BJJ | 101 | 표준 | 링크 | instructional_demo |  |
| 164 | [Outside Heel Hook](https://www.youtube.com/watch?v=jWWBO6tpk8I) | Ryan Ferguson | 42 | 표준 | 링크 | very_short |  |
| 165 | [Catch Wrestling Leg Lock Flow: Achilles Hold to Heel Hook / Leg Lock S](https://www.youtube.com/watch?v=_3UgDqUWoiI) | Scientific Wrestling | 285 | 표준 | 링크 |  | 0s Leg Lock Position & Structure; 85s Toe Hold Counter; 165s Heel Hook Setup; 21 |
| 166 | [Ashi garami Basics](https://www.youtube.com/watch?v=ZC8EbfLmO9o) | Shintaro Higashi | 334 | 표준 | 링크 |  |  |
| 167 | [ASHI GARAMI / SINGLE LEG X LEG LOCK ENTRIES, BODY LOCK COUNTER 👊🦊 S:4-](https://www.youtube.com/watch?v=1JNzeppElMw) | SilverFoxBJJ | 1410 | 표준 | 링크 | referee_likely, background_people_possible, instructional_demo | 24s ASHI GARAMI / SINGLE LEG X LEGLOCK ENTRI; 00:24 ASHI GARAMI / SINGLE LEG X L |
| 168 | [Back Bodylock to Heelhook  / SUBMISSION](https://www.youtube.com/watch?v=bjcVpANciog) | Some Kind Of Fighter | 253 | 표준 | 링크 |  |  |
| 169 | [Open guard entry into ashi garami](https://www.youtube.com/watch?v=-rC2XNaAiD0) | Straight Blast Gym Edmonton | 78 | 표준 | 링크 | referee_likely, background_people_possible, instructional_demo |  |
| 170 | [Seated Guard to Ashi Garami](https://www.youtube.com/watch?v=O2TSW44wwX4) | SwagJitsu | 53 | 표준 | 링크 | very_short |  |
| 171 | [Ashi Garami + Heel Hook](https://www.youtube.com/watch?v=pRqoNs4K7cI) | The Coop BJJ | 82 | 표준 | 링크 |  |  |
| 172 | [Inside Heel Hook in the 1st Round of ADCC West Coast Trials](https://www.youtube.com/watch?v=rn3k9IIg08o) | Troy Lives The Dream | 27 | 표준 | 링크 | referee_likely, background_people_possible, very_short |  |
| 173 | [04 Enter Single Leg X Guard From Shin To Shin](https://www.youtube.com/watch?v=BWuZVvfHrNw) | TurboNinjaKilla | 133 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 174 | [Heel Hook beauty by Chelsah Lyons](https://www.youtube.com/watch?v=Ie7o3UBLCQ8) | WarTribeGear | 23 | 표준 | 링크 | very_short |  |
| 175 | [Gordon Ryan’s WNO Inversion Heelhook - ZombieProofBJJ (BreakDown)](https://www.youtube.com/watch?v=mZ4Q3PL9iZ4) | ZombieProofBJJ | 52 | 표준 | 링크 | referee_likely, background_people_possible, edited_or_compilation, very_short |  |
| 176 | [Nicky Ryan X Pass Heel Hook - ZombieProofBJJ (BreakDown)](https://www.youtube.com/watch?v=LN_qUthuN-Y) | ZombieProofBJJ | 88 | 표준 | 링크 | referee_likely, background_people_possible, edited_or_compilation |  |
| 177 | [Sneaky Heel Hook Entry - ZombieProofBJJ (NoGi)](https://www.youtube.com/watch?v=s0Xkyg0BmYY) | ZombieProofBJJ | 87 | 표준 | 링크 | instructional_demo |  |
| 178 | [Heel Hook Escape Details 1) To Pressure Pass 2) To 50/50 Heel Hook - Z](https://www.youtube.com/watch?v=wchHX_9L_-A) | ZombieProofBJJ | 127 | 표준 | 링크 | instructional_demo |  |
| 179 | [D’Arce Choke vs Backstep Heel Hook Entry - ZombieProofBJJ (NoGi)](https://www.youtube.com/watch?v=xKNZcbfY008) | ZombieProofBJJ | 168 | 표준 | 링크 | referee_likely, background_people_possible, instructional_demo |  |
| 180 | [Saddle Heel Hook Escape To Heel Hook Options - ZombieProof Brazilian J](https://www.youtube.com/watch?v=upCoem5F0cU) | ZombieProofBJJ | 92 | 표준 | 링크 | instructional_demo |  |
| 181 | [Ashi Garami From Mount (Cummings vs Tonon EBI3) - ZombieProofBJJ (Brea](https://www.youtube.com/watch?v=GPV9bBiVrME) | ZombieProofBJJ | 125 | 표준 | 링크 | referee_likely, background_people_possible, edited_or_compilation |  |
| 182 | [Hip Clamp Leg Drag vs Ashi Garami Escape Attempt - ZombieProofBJJ (NoG](https://www.youtube.com/watch?v=X7GI2WdZXPQ) | ZombieProofBJJ | 51 | 표준 | 링크 | referee_likely, background_people_possible, instructional_demo, very_short |  |
| 183 | [Ashi Garami To Back Control - ZombieProofBJJ (NoGi)](https://www.youtube.com/watch?v=xGN9QenqOUs) | ZombieProofBJJ | 30 | 표준 | 링크 | background_people_possible, very_short |  |
| 184 | [Foolproof 411 Entry To HeelHook Finish - ZombieProofBJJ (LegLock Basic](https://www.youtube.com/watch?v=0PFzXei87KA) | ZombieProofBJJ | 117 | 표준 | 링크 | instructional_demo |  |
| 185 | [411 HeelHook Escape Drill - ZombieProofBJJ (NoGi)](https://www.youtube.com/watch?v=F24HyGJu9ak) | ZombieProofBJJ | 78 | 표준 | 링크 | instructional_demo |  |
| 186 | [Saddle Heel Hook Escape To 50/50 Heel Hook - ZombieProof Brazilian Jiu](https://www.youtube.com/watch?v=pCX38nCUGD0) | ZombieProofBJJ | 65 | 표준 | 링크 | background_people_possible, instructional_demo |  |
| 187 | [Fastest Heelhook Submission!](https://www.youtube.com/watch?v=VfvrjDRKhdk) | azigarami | 15 | 표준 | 링크 | very_short |  |
| 188 | [Brian Robertson heel hook: NAGA Abany](https://www.youtube.com/watch?v=X8DcFh10KME) | brian robertson | 122 | 표준 | 링크 | referee_likely, background_people_possible |  |
| 189 | [False Reap to Back Side 50/50 Heel Hook](https://www.youtube.com/watch?v=2D3LO7AtDf4) | douglas wasson | 129 | 표준 | 링크 |  |  |
| 190 | [John Danaher - Leg Locks and The Four Part System](https://www.youtube.com/watch?v=wMsYpNQyem8) | stuartcooperfilms | 639 | 표준 | 링크 | background_people_possible, instructional_demo | 107s Legacy of leg lock aversion |
| 191 | [Open Guard Honey Hole Entries](https://www.youtube.com/watch?v=AWvdcmCYwHs) | 10PATX | 56 | 미확인 | 링크 | referee_likely, background_people_possible, instructional_demo, very_short |  |
| 192 | [10th Planet Jiu-Jitsu Beaumont Advanced Leg Locks: Shelfing the legs](https://www.youtube.com/watch?v=Qzm-vDUbnOs) | 10th Planet Beaumont | 241 | 미확인 | 링크 |  |  |
| 193 | [20 Leg Locks, 4 Positions / The Updated 10th Planet Leg Lock Flow](https://www.youtube.com/watch?v=xSb2gvuaa0A) | 10th Planet Colorado Springs | 850 | 미확인 | 링크 |  |  |
| 194 | [Butterfly Guard to K-Guard & Leg Locks / Outside Ashi Entries](https://www.youtube.com/watch?v=ilQc_uqZCP0) | 10th Planet Colorado Springs | 127 | 미확인 | 링크 | instructional_demo |  |
| 195 | [K guard to 411](https://www.youtube.com/watch?v=wkPHi2q1Cbo) | 10th Planet St Louis | 41 | 미확인 | 링크 | very_short |  |
| 196 | [No Gi Jiu Jitsu Leg Locks: Unlocked for Beginners](https://www.youtube.com/watch?v=-cCkyag3Mss) | 5 Elements Studio Jiu-Jitsu &  | 367 | 미확인 | 링크 |  |  |
| 197 | [Mastering Leg Locks w/ Bobby Emmons - AMA ARMY](https://www.youtube.com/watch?v=iUDAlgAd_-I) | 5 Round Media | 1055 | 미확인 | 링크 | background_people_possible |  |
| 198 | [Heel hook. Triangle from knee shield. Arm bar from stacking.](https://www.youtube.com/watch?v=vRPmdqJr9-o) | 5am Birds of War | 168 | 미확인 | 링크 |  |  |
| 199 | [Estima Lock Canadian Style](https://www.youtube.com/watch?v=phwpjIuTXhg) | 99 Jiu-Jitsu HQ | 135 | 미확인 | 링크 |  |  |
| 200 | [Shakewell -  Leglock (Official Video)](https://www.youtube.com/watch?v=USCi-NmSGkk) | ALL BUT 6 | 126 | 미확인 | 링크 |  |  |
| 201 | [Brutal Toe Hold Setup from Reverse Half Guard / Chain to Kneebar / ATO](https://www.youtube.com/watch?v=hpfZ3BhQlZo) | ATOM Jiu Jitsu & Science | 239 | 미확인 | 링크 | instructional_demo |  |
| 202 | [02 WRESTLING Stepover toe hold and cross face](https://www.youtube.com/watch?v=7oeeectmCL0) | AWRESTLERBE | 367 | 미확인 | 링크 |  |  |
| 203 | [足関節　反則　ヒールフック　ＡＸＩＳ柔術千葉　船橋格闘技道場・ジム](https://www.youtube.com/watch?v=vgbKXy4FxGU) | AXISchibamovie | 32 | 미확인 | 링크 | very_short |  |
| 204 | [Half Butterfly Far Side Leg Ashi Entry](https://www.youtube.com/watch?v=yCMMWjOg-8M) | Aaron Benzrihem bjj | 334 | 미확인 | 링크 | instructional_demo |  |
| 205 | [SIMPLE Cross Ashi Entry AND Sweep](https://www.youtube.com/watch?v=q2BhS8R1dNs) | Aaron Benzrihem bjj | 377 | 미확인 | 링크 | instructional_demo |  |
| 206 | [3 Single Leg X Entries From Butterfly Guard](https://www.youtube.com/watch?v=C7TO2e5O3xs) | Aaron Benzrihem bjj | 462 | 미확인 | 링크 | referee_likely, background_people_possible, instructional_demo |  |
| 207 | [Gracie AZ - Mike heel hook finish](https://www.youtube.com/watch?v=_64zpvKRtfA) | Aaron Retford | 62 | 미확인 | 링크 |  |  |
| 208 | [heel hook defense](https://www.youtube.com/watch?v=EYjNvIGuSkk) | Abbott BJJ | 16 | 미확인 | 링크 | instructional_demo, very_short |  |
| 209 | [Is Outside Ashi a BAD position? Craig Jones and Lachlan Giles](https://www.youtube.com/watch?v=e8WR_o4EgKQ) | Absolute MMA St Kilda - Melbou | 629 | 미확인 | 링크 |  |  |
| 210 | [Learn Heel Hooks](https://www.youtube.com/watch?v=oeyvy8jJIbA) | Absolute MMA St Kilda - Melbou | 781 | 미확인 | 링크 |  |  |
| 211 | [Getting to the Saddle from Reverse De La Riva](https://www.youtube.com/watch?v=dhIJrv4DwGA) | Absolute MMA St Kilda - Melbou | 409 | 미확인 | 링크 |  |  |
| 212 | [Specific training and Q&A from the saddle/411/honey hole/inside sankak](https://www.youtube.com/watch?v=LDAvuayEjbo) | Absolute MMA St Kilda - Melbou | 455 | 미확인 | 링크 |  |  |
| 213 | [Kneebar from 50/50](https://www.youtube.com/watch?v=T73H6MgQr3I) | Absolute MMA St Kilda - Melbou | 269 | 미확인 | 링크 |  |  |
| 214 | [Kneebars from Back-step and 50/50 (Lachlan Giles)](https://www.youtube.com/watch?v=dIt0EnHvHJA) | Absolute MMA St Kilda - Melbou | 586 | 미확인 | 링크 |  |  |
| 215 | [K guard vs toe hold and straight foot lock (Lachlan Giles)](https://www.youtube.com/watch?v=6-HYU8Pbngg) | Absolute MMA St Kilda - Melbou | 152 | 미확인 | 링크 | referee_likely, background_people_possible |  |
| 216 | [The Leg Lock Anthology: An overview](https://www.youtube.com/watch?v=uoXlM2R109U) | Absolute MMA St Kilda - Melbou | 237 | 미확인 | 링크 |  |  |
| 217 | [50/50 guard escape](https://www.youtube.com/watch?v=1XIQHtfgkaQ) | Academia De Rujitsu Zen | 67 | 미확인 | 링크 | instructional_demo |  |
| 218 | [Outside heel hook. Naga 2023](https://www.youtube.com/watch?v=8Hg63mJJDH4) | Adam McConnell | 15 | 미확인 | 링크 | referee_likely, background_people_possible, very_short |  |
| 219 | [Second Jiu Jitsu Tournament - 25-0 Match - Close call Heel hook submis](https://www.youtube.com/watch?v=toS0QjzNoTo) | Adham Oudeif | 352 | 미확인 | 링크 | referee_likely, background_people_possible |  |
| 220 | [Top Foot Locks from 50/50](https://www.youtube.com/watch?v=bx3q4cYZEhw) | Agon Combat Jiu Jitsu | 765 | 미확인 | 링크 |  |  |
| 221 | [Aiden Mansour - Toe Hold Submission](https://www.youtube.com/watch?v=kNOSRNSZnrc) | Aiden Mansour | 36 | 미확인 | 링크 | very_short |  |
| 222 | [NAGA Ohio 2017 Men's Expert 179 Finals heel hook finish](https://www.youtube.com/watch?v=yq8qZ9E-cCY) | Aiyah702 | 90 | 미확인 | 링크 | referee_likely, background_people_possible |  |
| 223 | [Grappling Industries DETROIT 2018 No Gi Masters Absolute R1 Toehold Su](https://www.youtube.com/watch?v=9BqQyxFjqQ0) | Aiyah702 | 211 | 미확인 | 링크 | referee_likely, background_people_possible |  |
| 224 | [PGF Champion Kevin Beuhring Outside Heel Hooks Jayden Groner / PGF Wee](https://www.youtube.com/watch?v=sV6F2_ABp2o) | Alabama Twisters | 439 | 미확인 | 링크 |  |  |
| 225 | [Alan Belcher: How to defend the 411 leg lock position](https://www.youtube.com/watch?v=vftzn98EnS4) | Alan Belcher | 513 | 미확인 | 링크 | instructional_demo |  |
| 226 | [Max Bishop: How to defend the 411 leg lock position](https://www.youtube.com/watch?v=rvzgb67_XlY) | Alan Belcher | 178 | 미확인 | 링크 | instructional_demo |  |
| 227 | [154lbs Blue Belt heel hooks 220+ lbs brown belt](https://www.youtube.com/watch?v=Qv1v4Xo7UJc) | Alberto Serrano BJJ | 91 | 미확인 | 링크 |  |  |
| 228 | [RDLR to inside heel hook](https://www.youtube.com/watch?v=VpUYvAZd5r8) | Alberto Serrano BJJ | 66 | 미확인 | 링크 |  |  |
| 229 | [Ashi to X-Guard to Outside Ashi / How to BJJ Techniques](https://www.youtube.com/watch?v=ag6vD6NSupI) | Alberto Serrano BJJ | 134 | 미확인 | 링크 | instructional_demo |  |
| 230 | [X GUARD TO MUSUMECCI LEG LOCK](https://www.youtube.com/watch?v=L1vtyCwp9Y0) | Alberto Serrano BJJ | 62 | 미확인 | 링크 | referee_likely, background_people_possible |  |
| 231 | [Estima Lock](https://www.youtube.com/watch?v=APRe0UuMTvM) | Alberto Serrano BJJ | 118 | 미확인 | 링크 |  |  |
| 232 | [Straight Ashi Garami & Outside Heel Hooks - Highlight clips, details &](https://www.youtube.com/watch?v=ULEDZjf5AAg) | Alcateia Brazilian Jiu Jitsu | 301 | 미확인 | 링크 | edited_or_compilation, instructional_demo |  |
| 233 | [Heel Hooks in IBJJF](https://www.youtube.com/watch?v=RMwiDoiLVJY) | Alec Baulding | 250 | 미확인 | 링크 | referee_likely, background_people_possible |  |
| 234 | [How to approach passing in no gi while avoiding leg entanglements](https://www.youtube.com/watch?v=QaS3NMpPV0o) | Alec Baulding | 208 | 미확인 | 링크 | instructional_demo |  |
| 235 | [(Luta Livre) Queda Tesoura com Chave de Calcanhar !!!](https://www.youtube.com/watch?v=nlY7ng7hYvQ) | Alemão BJJ | 14 | 미확인 | 링크 | referee_likely, background_people_possible, very_short |  |
| 236 | [Alex Humen BJJ No Gi Heel Hook Win](https://www.youtube.com/watch?v=rCUwvF4ET9k) | Alex Humen BJJ | 97 | 미확인 | 링크 |  |  |
| 237 | [Alexander Volkanovski and Craig Jones Teach Knee Bar Technique](https://www.youtube.com/watch?v=ZRgo_0HLRRQ) | Alexander Volkanovski | 173 | 미확인 | 링크 | instructional_demo |  |
| 238 | [STRAIGHT ANKLE LOCK RECAP](https://www.youtube.com/watch?v=Wqat6yo1HAo) | Alpha BJJ | 372 | 미확인 | 링크 | edited_or_compilation |  |
| 239 | [MUST KNOW 5050 leglock drill for beginners! #leglocks #leglockdrill #n](https://www.youtube.com/watch?v=zGHY_2RLWjY) | Altruist Mixed Martial Arts | 346 | 미확인 | 링크 | instructional_demo |  |
| 240 | [Garry Tonon • Heel Hook from Berimbolo Defense Instructional at Dante ](https://www.youtube.com/watch?v=uhyscKEIgmk) | Amateur and Professional Grapp | 235 | 미확인 | 링크 | instructional_demo |  |
| 241 | [Rolling Toe Hold and Calf Crush by Gillian Silver of Brazen Martial Ar](https://www.youtube.com/watch?v=xXKWQ8ijzRQ) | Amateur and Professional Grapp | 183 | 미확인 | 링크 | background_people_possible |  |
| 242 | [Back Takes vs Leg Entanglements with AGF’s Brandon Quick](https://www.youtube.com/watch?v=m6R6z6Z0xPI) | American Grappling Federation | 167 | 미확인 | 링크 | referee_likely, background_people_possible |  |
| 243 | [My first brazilian jiu-jitsu match in the gi - loss to submission (str](https://www.youtube.com/watch?v=51CO6MrLjTg) | André Winther Kristiansen | 17 | 미확인 | 링크 | referee_likely, background_people_possible, very_short |  |
| 244 | [2nd Match   Won by Straight Ankle Lock, Subfighter NoGi Spring Challen](https://www.youtube.com/watch?v=IrHI0lc_gvA) | Angelg10PSD | 261 | 미확인 | 링크 | referee_likely, background_people_possible |  |
| 245 | [Heelhook from knee in belly](https://www.youtube.com/watch?v=suQezlFZJpY) | Animal | 49 | 미확인 | 링크 | very_short |  |
| 246 | [Estima-lock from modified butterfly guard](https://www.youtube.com/watch?v=OYwBmAtQyVA) | Animal | 46 | 미확인 | 링크 | very_short |  |
| 247 | [Heel hook escape](https://www.youtube.com/watch?v=h9zqDTYBbPE) | Animal | 125 | 미확인 | 링크 | instructional_demo |  |
| 248 | [BJJ Basics: High Mount Escape Guard Recovery, Base Out and or Leg Lock](https://www.youtube.com/watch?v=zx9d48Nlmyg) | Ante Dzolic | 287 | 미확인 | 링크 | instructional_demo |  |
| 249 | [Defending the Ankle Lock from Guard](https://www.youtube.com/watch?v=ArEZLebQVUM) | Ante Dzolic | 409 | 미확인 | 링크 |  |  |
| 250 | [How to do the Imanari Roll from standing.](https://www.youtube.com/watch?v=IPE__2_K5GI) | Anthony Hahn | 133 | 미확인 | 링크 | background_people_possible, instructional_demo |  |

## 다음 단계

1. 다운로드된 CC 파일부터 두 선수·단일 카메라·다리 얽힘 구간을 화면으로 확인하고, 심판/배경 인물/편집 구간을 분리한다.
2. 중복 의심 그룹과 같은 채널·이벤트를 하나의 독립 그룹으로 묶어 평가 분할 시 누수를 막는다.
3. 가림 수준(무릎/발목 보임·부분 가림·완전 가림)과 관절 소유권 정답을 만든 뒤 RTMO→RTMW 기성 출력의 위치/소유권 오류를 측정한다.
4. 표준 라이선스 후보는 링크로만 쓰고, 논문 그림·공개 데이터에 쓰려면 권리자 허락을 따로 받는다.

[YouTube 라이선스 안내](https://support.google.com/youtube/answer/2797468?hl=en)
