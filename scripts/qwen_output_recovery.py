"""Recover only an interrupted final JSONL write, retaining original bytes for audit."""


def repair_interrupted_tail(path, expected_ids):
    import hashlib
    import json
    import os
    from pathlib import Path
    import time

    path = Path(path)
    if not path.exists():
        return {'repaired': False, 'saved_rows': 0}
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    seen = set()
    bad = []
    for number, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            bad.append(number)
            continue
        identity = row.get('custom_id') if isinstance(row, dict) else None
        if identity not in expected_ids or identity in seen:
            raise RuntimeError('Unexpected or duplicate saved ID; refusing automatic repair')
        seen.add(identity)
    if bad and bad != [len(lines) - 1]:
        raise RuntimeError('Corruption is not confined to the last record; refusing automatic repair')
    missing_newline = bool(raw) and not raw.endswith(b'\n')
    if not bad and not missing_newline:
        return {'repaired': False, 'saved_rows': len(seen)}
    directory = path.parent/'recovery'
    directory.mkdir(exist_ok=True)
    stamp = str(time.time_ns())
    backup = directory/(path.name + '.' + stamp + '.original')
    def durable_write(target, data, mode='xb'):
        with target.open(mode) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    # Preserve every byte before replacing the active file.
    durable_write(backup, raw)
    kept = b''.join(lines[:-1]) if bad else raw
    if kept and not kept.endswith(b'\n'):
        kept += b'\n'
    if bad:
        durable_write(directory/(path.name + '.' + stamp + '.quarantined'), lines[-1])
    report = dict(repaired=True, file=path.name, saved_rows=len(seen),
                  quarantined_records=len(bad), original_sha256=hashlib.sha256(raw).hexdigest(),
                  repaired_sha256=hashlib.sha256(kept).hexdigest(), backup=str(backup),
                  note='Only an unparseable final record was removed; valid model answers were preserved.'
                       if bad else 'Added missing trailing newline; no records removed.')
    durable_write(directory/(path.name + '.' + stamp + '.json'), json.dumps(report, indent=2).encode())
    temporary = path.with_name(path.name + '.recovery-' + stamp)
    durable_write(temporary, kept)
    temporary.replace(path)
    path.parent.joinpath('recovery_report.json').write_text(json.dumps(report, indent=2))
    return report
