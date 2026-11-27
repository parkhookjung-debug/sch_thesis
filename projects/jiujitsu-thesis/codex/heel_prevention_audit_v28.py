"""Read-only snapshot of existing human labels and source-context readiness."""
import argparse
import re
from pathlib import Path

from heel_interval_v26 import packet_id
from heel_prevention_process_v28 import analyse
from heel_setup_geometry_probe_v1 import read, sha, write


def snapshot(packet_folder, answers, provenance_path, output, alignment_tolerance_s=.1):
    packet_path = packet_folder / 'packet.json'
    packet = read(packet_path); raw = dict(packet); ident = raw.pop('packet_id')
    if packet_id(raw) != ident:
        raise ValueError('Packet identity changed')
    access_path = answers / 'access.json'; access = read(access_path)
    if access['qa'] is not False or access['packet_id'] != ident:
        raise ValueError('Real annotation store required')
    head = answers / 'reviewer_1/head.json'; before = sha(head); revision = read(head)['revision']
    if not isinstance(revision, str) or not re.fullmatch('[0-9a-f]{64}', revision):
        raise ValueError('Invalid review revision')
    revision_path = answers / 'reviewer_1/revisions' / (revision + '.json')
    if sha(revision_path) != revision:
        raise ValueError('Review revision changed')
    protected = {str(p.resolve()): sha(p) for p in (packet_path, provenance_path, head, revision_path)}
    for media in packet['media'].values():
        path = (packet_folder / media['video']).resolve()
        if not path.is_relative_to(packet_folder.resolve()) or sha(path) != media['sha256']:
            raise ValueError('Review video changed')
        protected[str(path)] = media['sha256']
    provenance = read(provenance_path); review = read(revision_path)['review']
    result = analyse(packet, review, provenance, alignment_tolerance_s)
    result['review_revision'] = revision
    result['source_context_readiness'] = dict(
        all_sources_previously_used_for_development=provenance.get('reused_sources_not_new') is True,
        whole_attempt_context_verified=False, athlete_identity_certified=False,
        original_rights_unchanged=True, optimizer_approved=False, clinical_outcomes_collected=False,
        short_clips_cannot_establish_early_warning=True,
        next_data_requirement='Continuous single-view attempts including before control and after release; matched non-heel controls; separate source groups')
    if any(sha(Path(p)) != h for p, h in protected.items()) or sha(head) != before:
        raise ValueError('Inputs changed during read-only snapshot')
    folder = output / revision; folder.mkdir(parents=True, exist_ok=True)
    write(folder / 'input_snapshot.json', dict(packet=packet, review=review, provenance=provenance))
    write(folder / 'process_audit.json', result)
    text = report(result)
    report_path = folder / 'status.md'
    if report_path.exists() and report_path.read_text(encoding='utf-8') != text:
        raise ValueError('Refusing to replace a frozen report')
    if not report_path.exists():
        report_path.write_text(text, encoding='utf-8')
    receipt = dict(schema='heel-prevention-audit-receipt-v28', review_revision=revision,
        protected=protected, protected_inputs_unchanged=True, human_answers_modified=False,
        code_sha256=sha(Path(__file__)), analysis_code_sha256=sha(Path(__file__).with_name('heel_prevention_process_v28.py')),
        result_sha256=sha(folder / 'process_audit.json'), report_sha256=sha(report_path),
        new_model_calls=0, training_steps=0, independent_accuracy=None, clinical_results=None)
    write(folder / 'receipt.json', receipt)
    print(dict(output=str(folder), submitted=result['review_status']['submitted'],
        confirmed_segments=sum(n for label, n in result['review_status']['counts'].items() if label != 'unreviewed'),
        process_candidates=result['temporal_candidates'], clinical_results=None, answers_modified=False))
    return result, receipt


def report(result):
    status = result['review_status']
    lines = ['# 부상 예방 지원 연구: 현재 자료 점검 v28', '',
        '기존 추적 및 구간 검토 연구에 제어 상태, 탭, 해제 과정 분석을 연결한다.',
        '이 보고서는 부상 확률, 안전 판정 또는 예방 효과의 검증 결과가 아니다.', '',
        f"- 실제 답지 제출: {'완료' if status['submitted'] else '미완료'}",
        f"- 확인된 구간: {sum(n for label, n in status['counts'].items() if label != 'unreviewed')}개",
        f"- 미검토 구간: {status['pending_segments']}개",
        f"- 기존 영상: {len(result['clips'])}개 / 원본 그룹 {result['original_sources']}개",
        f"- 제출 답지에서 분석한 제어 구간: {result['visible_control_episodes']}개",
        f"- 표시된 탭·해제 사건: {result['observed_event_annotations']}개",
        f"- 시간상 연결 후보: {result['temporal_candidates']}개 / 동일 시도 연결 확인: 0개", '',
        '| 영상 | 길이(초) | 제어 확인(초) | 판단 불가(초) | 미검토(초) | 사건 검토 |',
        '|---|---:|---:|---:|---:|---|']
    for c in result['clips']:
        s = c['state_seconds']
        lines.append(f"| {c['id']} | {c['duration_s']:.3f} | {s['heel_control_visible']:.3f} | {s['unassessable']:.3f} | {s['unreviewed']:.3f} | {c['events_status']} |")
    lines += ['', '## 다음 실험에 필요한 보완', '',
        '- 현재 3~8초 개발 클립만으로 기술 시작 전 탐지나 탭 이후 해제 과정을 보장할 수 없다.',
        '- 제어 전부터 해제 후까지 이어지는 단일 시점 영상과 다른 하체 제어 사례를 확보한다.',
        '- 기존 구간 수정 화면을 재사용한다. 탭·해제가 안 보이면 사건 없음이 아니라 관측 불가로 남긴다.',
        '- 현재 사건 항목은 유형별 완전 검토 여부와 행위자 연결을 담지 않는다. 사건이 미표시됐다고 음성 정답으로 사용하지 않는다.',
        '- 제어 시작→탭, 탭→해제 시각 차이는 후보만 산출한다. 동일 시도·행위자 확인과 관측 경계가 확보된 뒤 과정 통계로 사용한다.',
        '- F1·오탐·시각 오차는 독립 기준과 평가 가능한 영상 확보 후 산출한다. 현재 성능 개선 수치는 없다.',
        '- 실제 부상 기록 없는 상태에서 시간 간격을 위험 점수나 위험 임계값으로 변환하지 않는다.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--packet', type=Path, required=True); p.add_argument('--answers', type=Path, required=True)
    p.add_argument('--provenance', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--alignment-tolerance', type=float, default=.1)
    a = p.parse_args(); snapshot(a.packet, a.answers, a.provenance, a.output, a.alignment_tolerance)
