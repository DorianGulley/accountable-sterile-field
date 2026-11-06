"""Validate and upload full-run outputs, then write a verified local deletion receipt."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import uuid


def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate_results(run_dir):
    result_dir = run_dir/'results'
    required = {'out_qwen_bf16.jsonl', 'run.log', 'vllm.log', 'manifest.csv', 'build.log',
                'status.json', 'selection.json', 'config.json', 'environment.txt'}
    missing = [name for name in required if not (result_dir/name).is_file()]
    if missing:
        raise ValueError('Missing submission files: ' + ', '.join(sorted(missing)))
    if json.loads((run_dir/'config.json').read_text()) != json.loads((result_dir/'config.json').read_text()):
        raise ValueError('Downloaded config differs from this run')
    status = json.loads((result_dir/'status.json').read_text())
    if status.get('stage') not in {'complete', 'needs_review'}:
        raise ValueError('Full run has not finished')
    selection = json.loads((result_dir/'selection.json').read_text())
    qids = {r['qid'] for r in selection}
    if len(selection) != 2840 or len(qids) != 2840:
        raise ValueError('Expected all 2,840 unique windows')
    expected = {q+'|'+c for q in qids for c in ('C0','C1','C2','C3','C4','C4g')}
    rows = [json.loads(line) for line in (result_dir/'out_qwen_bf16.jsonl').read_text().splitlines()]
    if len(rows) != 17040 or {r['custom_id'] for r in rows} != expected:
        raise ValueError('Expected exactly 17,040 unique full-run units')
    if any('error' in r or r.get('finish') != 'stop' for r in rows):
        raise ValueError('Output contains request errors or truncated responses requiring separate review')
    if status.get('invalid_or_error_rows', 0) or status['stage'] == 'needs_review':
        validate_format_review(run_dir, rows, status)
    elif any(r.get('invalid_parts', 0) for r in rows):
        raise ValueError('Invalid intermediate answers are not accounted for by the status/review')
    with (result_dir/'manifest.csv').open() as stream:
        manifest = list(csv.DictReader(stream))
    if len(manifest) != 2840 or {r['qid'] for r in manifest} != qids:
        raise ValueError('Manifest does not cover the complete selection')
    return result_dir


def validate_format_review(run_dir, rows, status):
    """Bind the reviewed model failures to the exact, unchanged result bytes."""
    review_dir = run_dir/'review'
    report = json.loads((review_dir/'malformed_responses.json').read_text())
    if not (review_dir/'malformed_responses.md').is_file():
        raise ValueError('Missing readable format-review report')
    if report.get('source_sha256') != digest(run_dir/'results/out_qwen_bf16.jsonl'):
        raise ValueError('Format review is stale: results changed after review')
    records = report.get('records', [])
    affected = {record['custom_id'] for record in records}
    count = status.get('invalid_or_error_rows')
    if (report.get('total_units') != len(rows) or report.get('affected_units') != count
            or len(records) != count or len(affected) != count or not count):
        raise ValueError('Format review does not account for the reported failures')
    reasons = {}
    for record in records:
        line = record.get('source_line', 0)
        if not isinstance(line, int) or not 1 <= line <= len(rows):
            raise ValueError('Invalid reviewed source line')
        row = rows[line - 1]
        if row['custom_id'] != record['custom_id']:
            raise ValueError('Reviewed response ID differs from the source line')
        issues = set(record.get('reasons', []))
        if not issues or not issues <= {'invalid_intermediate_part', 'invalid_final_answer'}:
            raise ValueError('Review contains an unsupported failure type')
        if ('invalid_intermediate_part' in issues) != bool(row.get('invalid_parts', 0)):
            raise ValueError('Reviewed intermediate failure differs from the output')
        if 'invalid_final_answer' in issues and not record.get('final_issues'):
            raise ValueError('Final-answer failure lacks a review explanation')
        for issue in issues:
            reasons[issue] = reasons.get(issue, 0) + 1
    if any(row.get('invalid_parts', 0) and row['custom_id'] not in affected for row in rows):
        raise ValueError('Intermediate failures missing from review')
    if report.get('counts_by_reason') != reasons:
        raise ValueError('Review reason counts differ from the reviewed records')
    return report


def verify_receipt(run_dir):
    receipt = json.loads((run_dir/'upload_receipt.json').read_text())
    if receipt.get('verified') is not True:
        raise ValueError('No verified upload receipt')
    if receipt.get('config_sha256') != digest(run_dir/'config.json'):
        raise ValueError('Upload receipt belongs to a different configuration')
    for name, expected in receipt['files_sha256'].items():
        if Path(name).name != name or digest(run_dir/'results'/name) != expected:
            raise ValueError('Submission changed after upload: ' + name)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--team')
    parser.add_argument('--validate-only', action='store_true', help='Check local submission without network calls')
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    result_dir = validate_results(run_dir)
    status = json.loads((result_dir/'status.json').read_text())
    review = (validate_format_review(run_dir,
              [json.loads(line) for line in (result_dir/'out_qwen_bf16.jsonl').read_text().splitlines()], status)
              if status.get('invalid_or_error_rows', 0) else None)
    if args.validate_only:
        print('Submission validated: 17,040 unique units, 2,840 windows;',
              review['affected_units'] if review else 0, 'reviewed format failures retained. Nothing uploaded.')
        return
    if not args.team or not re.fullmatch('[A-Za-z0-9-]+', args.team):
        parser.error('TEAM is required for upload and must contain only letters, digits, and hyphens')
    if review:
        import shutil
        for name in ('malformed_responses.json', 'malformed_responses.md'):
            shutil.copyfile(run_dir/'review'/name, result_dir/name)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    destination = 'gs://bucket-surgery-students-qwen/results/' + args.team + '-qwen/' + stamp
    # Deliberately publish only results and reproducibility metadata, never credentials/frames.
    names = ['out_qwen_bf16.jsonl','run.log','vllm.log','manifest.csv','build.log',
             'status.json','selection.json','config.json','environment.txt',
             'pipeline.log','smoke.log','out_smoke.jsonl','smoke_validation.json','recovery_report.json',
             'malformed_responses.json','malformed_responses.md']
    files = [result_dir/name for name in names if (result_dir/name).is_file()]
    hashes = {p.name: digest(p) for p in files}
    config = json.loads((run_dir/'config.json').read_text())
    def cloud(*parts):
        return subprocess.check_output(['gcloud','storage',*map(str,parts),
                                        '--project='+config['project']], text=True)
    for path in files:
        cloud('cp', path, destination+'/'+path.name)
        # Check remote bytes as well as cp's exit code before publishing completion.
        metadata = json.loads(cloud('objects','describe',destination+'/'+path.name,'--format=json'))
        import base64
        if metadata.get('md5_hash') != base64.b64encode(bytes.fromhex(digest(path,'md5'))).decode():
            raise ValueError('Remote checksum mismatch for ' + path.name)
    marker = dict(team=args.team, model='qwen', uploaded_utc=stamp, units=17040,
                  md5_out=digest(result_dir/'out_qwen_bf16.jsonl','md5'), files_sha256=hashes)
    marker['reviewed_format_failure_units'] = review['affected_units'] if review else 0
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/'UPLOAD_COMPLETE.json'
        path.write_text(json.dumps(marker,indent=2))
        cloud('cp',path,destination+'/UPLOAD_COMPLETE.json')
    if json.loads(cloud('cat',destination+'/UPLOAD_COMPLETE.json')) != marker:
        raise ValueError('Could not verify remote completion marker')
    receipt = dict(verified=True, uri=destination+'/UPLOAD_COMPLETE.json',
                   config_sha256=digest(run_dir/'config.json'), files_sha256=hashes)
    (run_dir/'upload_receipt.json').write_text(json.dumps(receipt,indent=2))
    print('Verified upload:',receipt['uri'])


if __name__ == '__main__':
    main()
