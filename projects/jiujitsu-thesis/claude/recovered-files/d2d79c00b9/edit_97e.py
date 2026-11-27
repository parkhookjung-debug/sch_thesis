p_in = 'D:/Assign/JIUJITSU/docs/paper_draft_v97d.md'
p_out = 'D:/Assign/JIUJITSU/docs/paper_draft_v97e.md'
s = open(p_in, encoding='utf-8').read()
CH = []


def rep(a, b, note):
    global s
    assert a in s, a[:80]
    s = s.replace(a, b, 1); CH.append(note)


ABS = '''## Abstract

Leg entanglement in Brazilian jiu-jitsu (BJJ) makes the two athletes' legs cross and press together, so athlete-specific joint positions are hard to obtain from video.
Without proposing a new model, we apply an off-the-shelf 2D pose pipeline (RTMO→RTMW) and six comparison models, without training or tuning, to single-camera public videos and evaluate how hip, knee and ankle estimates fail.
We separate position errors from ownership errors and compare them by joint-level occlusion (visible, self-occlusion, opponent-occlusion, undecidable).
One annotator labelled 234 keyframes (2,808 joints, 1,764 scorable) from 25 Creative Commons source groups (17 leg-entanglement, 8 comparison), three public live sparring sessions and 10 independent live groups not used to design the method.
The main model's accuracy (correct athlete within 5% of the body-box diagonal) was 0.622 (95% CI 0.547–0.694), falling from 0.66 (visible) to 0.55 (self-occlusion) and 0.43 (opponent-occlusion).
The most frequent error was the opponent-joint swap: 21% of scorable joints, more than position drift (14%), and 30% under opponent-occlusion.
Given the correct athlete assignment, swaps fell from 369 to 134, so about two thirds arose at the athlete-assignment step.
Of 2D knee angles, 26.3% used an opponent joint, with a median error of 41.9° (6.9° with own joints only); even at joint scores ≥0.8, 20% were opponent joints.
Comparison models reached 0.35–0.56. Scoring the same predictions with OKS-based AP changed the model ranking, and 16–34% of athletes passing OKS ≥0.5 contained an opponent joint; the Harmony4D pseudo ground truth showed the same direction (grappling below MMA).
A second annotator agreed on 35 frames (coordinates within 0.05·s 95.5%, ownership 98.5%, occlusion κ 0.69).
The group-level leg-entanglement hypothesis was not supported; in exploratory regression, errors related to opponent-occlusion (odds ratio 0.32), box overlap (0.55 per SD) and actually entangled frames (swap odds 2.75×; live entangled-frame accuracy 0.45).
Follow-up tracking and mask methods showed some gains on development data, but none passed the pre-registered criteria.
This is an exploratory 2D evaluation based on a single annotator and does not estimate injury risk or joint load.

Keywords: Brazilian jiu-jitsu, leg entanglement, 2D pose estimation, occlusion, joint ownership

'''
rep('\n## 1. 서론', '\n' + ABS + '## 1. 서론', '초록 뒤: 영문 Abstract와 Keywords 5개 추가')
rep('(※ [확인 필요] 표시는 투고 전 원문 서지 확인 필요)\n', '', '참고문헌 머리 "(※ [확인 필요] …)" 한 줄 삭제')
rep('독립 실전 세트(G71–G80)의 2차 검토 15장은 진행 중이므로, 이 절의 일치도는 기존 35장의 값이다.',
    'G71–G80 15장의 2차 검토는 아직 끝나지 않았으므로(완료 시 일치도에 반영), 이 절의 일치도는 기존 35장의 값이다.', '6.7절: G71–G80 15장 표현 통일')
rep('독립 실전 세트의 2차 주석(15장 준비됨), 주석자 내 일치도 측정이 필요하다.',
    'G71–G80 15장의 2차 검토 완료(아직 끝나지 않았으며 완료 시 일치도에 반영), 주석자 내 일치도 측정이 필요하다.', '8.4절: G71–G80 15장 표현 통일')
rep('일치도는 2차 주석자 1명, 35장(16그룹, 전체 234장의 15%)으로만 측정했다(독립 실전 세트의 2차 주석 15장은 진행 예정).',
    '일치도는 2차 주석자 1명, 35장(16그룹, 전체 234장의 15%)으로만 측정했다. G71–G80 15장의 2차 검토는 아직 끝나지 않았다(완료 시 일치도에 반영).', '9장 정답과 일치도: G71–G80 15장 표현 통일')
rep('독립 실전 세트의 2차 주석은 아직 없다.', 'G71–G80 15장의 2차 검토는 아직 끝나지 않았다.', '9장 표본 크기: 같은 표현으로 통일')
rep('- 기성 모델의 학습 자료에 BJJ 다리 얽힘이 있었는지는 확인할 수 없다.',
    '- 기성 모델의 학습 자료에 BJJ 다리 얽힘이 있었는지는 확인할 수 없다.\n'
    '- **모델 설정 민감도**: 모든 모델은 공개 가중치와 기본 설정(관절 신뢰도 문턱 0.3, 박스 IoU로 정하는 선수 연결 규칙)을 그대로 썼다. 문턱이나 연결 규칙을 바꿨을 때 결과가 얼마나 달라지는지는 10% 기준을 함께 보고한 것 외에는 재지 않았다.',
    '9장: 모델 설정 민감도 항목 추가')
s = s.replace('**논문 초안 v97d — 2026-10-18', '**논문 초안 v97e — 2026-10-19', 1)
s = s.replace('### v97d에서 바뀐 점\n', '### v97e에서 바뀐 점\n\n| 위치 | 바뀐 내용 |\n| --- | --- |\n' + '\n'.join(f'| — | {c} |' for c in CH) + '\n\n### v97d에서 바뀐 점\n', 1)
open(p_out, 'w', encoding='utf-8').write(s)
print('\n'.join(CH))
import re
ab = ABS.split('Keywords')[0].replace('## Abstract', '')
print('abstract words', len(re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-–×≥%°/'()]*", ab)))
