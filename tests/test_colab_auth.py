"""[colab].auth 配置解析、命令透传、SSH ProxyCommand 与 doctor 摘要测试。"""
from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import pytest

from mlbridge import cli, colab_runner, core, ssh_observe


def _write_settings(tmp_path: Path, monkeypatch, colab_block: str = '') -> Path:
    cfg_dir = tmp_path / 'config' / 'mlbridge'
    cfg_dir.mkdir(parents=True, exist_ok=True)
    path = cfg_dir / 'settings.toml'
    pw = tmp_path / 'pw'
    rc = tmp_path / 'rclone.conf'
    pw.write_text('dummy\n', encoding='utf-8')
    rc.write_text('[gdrive]\ntype = drive\n', encoding='utf-8')
    path.write_text(
        '[storage]\n'
        'remote = "gdrive"\n'
        'prefix = "mlbridge"\n'
        f'password_file = "{pw}"\n'
        f'rclone_config = "{rc}"\n'
        f'{colab_block}',
        encoding='utf-8',
    )
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'config'))
    return path


def test_default_colab_auth_values_and_validation(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path / 'absent'))
    assert core.default_colab_auth(allow_missing_settings=True) is None
    assert core.colab_auth_args(allow_missing_settings=True) == []
    with pytest.raises(core.BridgeError, match='找不到配置文件'):
        core.default_colab_auth()

    _write_settings(tmp_path, monkeypatch, '[colab]\ndefault_gpu = "L4"\n')
    assert core.default_colab_auth() is None
    assert core.colab_auth_args() == []
    assert core.colab_cmd_hint('sessions') == 'colab sessions'

    _write_settings(tmp_path, monkeypatch, '[colab]\nauth = "ADC"\n')
    assert core.default_colab_auth() == 'adc'
    assert core.colab_auth_args() == ['--auth', 'adc']
    assert core.colab_cmd_hint('ssh', '-s', 's1') == 'colab --auth adc ssh -s s1'

    _write_settings(tmp_path, monkeypatch, '[colab]\nauth = "oauth2"\n')
    assert core.default_colab_auth() == 'oauth2'
    assert core.colab_auth_args() == ['--auth', 'oauth2']

    for bad in ('"invalid"', 'true', '123'):
        _write_settings(tmp_path, monkeypatch, f'[colab]\nauth = {bad}\n')
        with pytest.raises(core.BridgeError, match='colab.auth'):
            core.default_colab_auth()
        # 提示辅助函数降级输出裸命令，不掩盖原始异常。
        assert core.colab_cmd_hint('sessions') == 'colab sessions'


def test_colab_runner_cli_prepends_auth_before_subcommand(tmp_path, monkeypatch):
    seen = []

    def fake_proc(cmd, **kwargs):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout='')

    monkeypatch.setattr(colab_runner, 'proc', fake_proc)

    _write_settings(tmp_path, monkeypatch, '[colab]\ndefault_gpu = "A100"\n')
    colab_runner.cli('sessions', capture=True, timeout=10)
    assert seen[-1] == ['colab', 'sessions']

    _write_settings(tmp_path, monkeypatch, '[colab]\nauth = "adc"\n')
    colab_runner.cli('new', '-s', 'job1', '--gpu', 'A100')
    assert seen[-1] == ['colab', '--auth', 'adc', 'new', '-s', 'job1', '--gpu', 'A100']


def test_ssh_observe_propagates_colab_auth_in_proxy_command(tmp_path, monkeypatch):
    _write_settings(tmp_path, monkeypatch, '[colab]\nauth = "adc"\n')
    store = tmp_path / 'sessions.json'
    store.write_text(json.dumps({
        'mlb-1': {
            'name': 'mlb-1',
            'token': 'tok',
            'url': 'https://colab.example/1',
            'endpoint': 'ep-1',
        }
    }), encoding='utf-8')
    monkeypatch.setenv('MLBRIDGE_COLAB_SESSIONS', str(store))

    fake_colab = tmp_path / 'colab'
    fake_colab.write_text('', encoding='utf-8')
    fake_colab.chmod(0o755)
    monkeypatch.setattr(ssh_observe.shutil, 'which', lambda _: str(fake_colab))

    key = tmp_path / 'id_ed25519'
    key.write_text('key', encoding='utf-8')
    key.chmod(0o600)

    captured = []

    def fake_run(argv, *, timeout):
        captured.append(argv)
        return subprocess.CompletedProcess(argv, 0, None, '')

    monkeypatch.setattr(ssh_observe, '_run', fake_run)
    assert ssh_observe.ssh_observe('mlb-1', identity=str(key)) == 0
    proxy = next(o for o in captured[0] if o.startswith('ProxyCommand='))
    parts = shlex.split(proxy.removeprefix('ProxyCommand='))
    assert parts[1:3] == ['--auth', 'adc']
    assert parts.index('--auth') < parts.index('ssh')

    _write_settings(tmp_path, monkeypatch, '[colab]\nauth = "bogus"\n')
    with pytest.raises(core.BridgeError, match='colab.auth'):
        ssh_observe.ssh_observe('mlb-1', identity=str(key))


def test_colab_auth_status_summary_without_leaking(tmp_path, monkeypatch):
    monkeypatch.delenv('GOOGLE_APPLICATION_CREDENTIALS', raising=False)
    gcloud_dir = tmp_path / 'gcloud'
    monkeypatch.setenv('CLOUDSDK_CONFIG', str(gcloud_dir))

    _write_settings(tmp_path, monkeypatch, '[colab]\n')
    assert 'default' in cli._colab_auth_status()

    _write_settings(tmp_path, monkeypatch, '[colab]\nauth = "adc"\n')
    assert 'MISSING' in cli._colab_auth_status()

    gcloud_dir.mkdir(parents=True)
    cred = gcloud_dir / 'application_default_credentials.json'
    cred.write_text('{"refresh_token": "TOP-SECRET-TOKEN"}', encoding='utf-8')
    cred.chmod(0o600)
    status = cli._colab_auth_status()
    assert 'EXISTS' in status
    assert '0o600' in status
    assert 'TOP-SECRET-TOKEN' not in status

    custom = tmp_path / 'custom-adc.json'
    monkeypatch.setenv('GOOGLE_APPLICATION_CREDENTIALS', str(custom))
    assert 'MISSING' in cli._colab_auth_status()
    assert str(custom) in cli._colab_auth_status()

    _write_settings(tmp_path, monkeypatch, '[colab]\nauth = "wrong"\n')
    assert 'INVALID' in cli._colab_auth_status()
