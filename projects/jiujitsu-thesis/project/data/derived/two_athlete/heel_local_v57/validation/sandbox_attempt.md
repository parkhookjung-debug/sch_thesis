# Validation environment record

The first un-escalated full-suite run executed 751 tests and reported 20 errors.
All 20 were `PermissionError: [WinError 5]` during `os.replace` in temporary QA
annotation-store fixtures under the Windows sandbox temporary directory.
No real annotation store was used. The production annotation code was not changed.

The approved native rerun used the same test registry and passed all 751 tests.
Its full output is preserved in `tests_C.txt`. Deployment additionally reruns
the registry in both C staging and D project environments.
