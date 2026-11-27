p = 'D:/Assign/JIUJITSU/tools/two_athlete/paper_tpl_v2_build.py'; s = open(p, encoding='utf-8').read()
R = [("'Hinz, M. et al. (2021)", "'Hinz, M.; Kleim, B.D.; Berthold, D.P.; Geyer, S.; Lambert, C.; Imhoff, A.B.; Mehl, J. (2021)"),
     ("'Piekarski, M. et al. (2026)", "'Piekarski, M.; Kreiswirth, E.; Barber Foss, K.; Jimenez, M.L.; Myer, G.D.; Montalvo, A.M. (2026)"),
     ("'Zhang, S.-H.; Li, R.; Dong, X. et al. (2019)", "'Zhang, S.-H.; Li, R.; Dong, X.; Rosin, P.L.; Cai, Z.; Han, X.; Yang, D.; Huang, H.-Z.; Hu, S.-M. (2019)"),
     ("'Aulton, C.; Wakili, L.; Strafford, B.W.; Davids, K.; Chiu, C.-Y. et al. (2025)", "'Aulton, C.; Wakili, L.; Strafford, B.W.; Davids, K.; Chiu, C.-Y. (2025)"),
     ("'Maier-Hein, L.; Eisenmann, M.; Reinke, A. et al. (2018)", "'Maier-Hein, L.; Eisenmann, M.; Reinke, A.; Onogur, S.; Stankovic, M.; Scholz, P.; Arbel, T.; Bogunovic, H.; Bradley, A.P.; Carass, A.; Feldmann, C.; Frangi, A.F.; Full, P.M.; van Ginneken, B.; Hanbury, A.; Honauer, K.; Kozubek, M.; Landman, B.A.; März, K.; Maier, O.; Maier-Hein, K.; Menze, B.H.; Müller, H.; Neher, P.F.; Niessen, W.; Rajpoot, N.; Sharp, G.C.; Sirinukunwattana, K.; Speidel, S.; Stock, C.; Stoyanov, D.; Taha, A.A.; van der Sommen, F.; Wang, C.-W.; Weber, M.-A.; Zheng, G.; Jannin, P.; Kopp-Schneider, A. (2018)")]
for a, b in R:
    assert s.count(a) == 1, a; s = s.replace(a, b)
# in-text labels stay "et al." (3+ authors): mark these entries as multi-author
s = s.replace(" 1: (['Hinz'], 1,", " 1: (['Hinz'], 1,").replace(" 55: (['Aulton'], 1,", " 55: (['Aulton'], 1,")
open(p, 'w', encoding='utf-8').write(s); print('ok')
