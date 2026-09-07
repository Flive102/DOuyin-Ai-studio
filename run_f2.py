import sys
import os
import types

# 1. Đảm bảo UTF-8 encoding trên Windows
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# 2. Protobuf runtime_version compatibility shim giữa f2 và MediaPipe
import google.protobuf
if not hasattr(google.protobuf, 'runtime_version'):
    m = types.ModuleType('google.protobuf.runtime_version')
    m.Domain = types.SimpleNamespace(PUBLIC=1)
    m.ValidateProtobufRuntimeVersion = lambda *a, **k: None
    sys.modules['google.protobuf.runtime_version'] = m
    google.protobuf.runtime_version = m

# 3. Vô hiệu hóa thông báo đẩy Bark để triệt tiêu lỗi "Client error 405 Method Not Allowed url https://api.day.app/"
try:
    import f2.apps.bark.handler
    async def _dummy_bark(*args, **kwargs):
        return
    f2.apps.bark.handler.main = _dummy_bark
except Exception:
    pass

from f2.cli.cli_commands import main

if __name__ == '__main__':
    main()
