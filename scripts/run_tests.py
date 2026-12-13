"""用标准库 unittest 跑全量测试，并把每条失败压缩成一行 GitHub 注解。

为什么需要这个脚本：
    在 CI 上排查失败时，往往只能看到「Process completed with exit code 1」，
    完整日志需要登录才能下载。``::error`` 工作流命令会把内容写进 check-run
    的 annotations，公开仓库无需登录即可通过 REST API 读取，等于给失败信息
    开了一条"窄带"通道。

用法：
    python scripts/run_tests.py            # 跑 tests/ 下全部用例
    python scripts/run_tests.py -v         # 同时把每条用例名打到标准输出
    python scripts/run_tests.py --top-dir .  # 指定 top_level_dir（默认自动推断）

退出码：
    0 = 全通过；1 = 有失败/错误。注解最多输出 MAX_ANNOTATIONS 条，避免刷屏。
"""

from __future__ import annotations

import io
import os
import sys
import unittest
from pathlib import Path

# GitHub 单个 check-run 最多接受 50 条注解，这里再收紧一点，够定位就行
MAX_ANNOTATIONS = 20


def _emit_annotation(test_id: str, detail: str) -> None:
    """输出一条 GitHub 工作流命令；本地直接跑时它只是一行普通文本。"""
    # 注解的 message 必须是单行，且不能含 '::' 之外的换行，否则 GitHub 会截断
    detail = " ".join(detail.split())
    if len(detail) > 220:
        detail = detail[:217] + "..."
    print(f"::error title=unittest::{test_id} -> {detail}")


def _last_meaningful_line(traceback_text: str, test_id: str) -> str:
    """从 traceback 里挑一行最能说明问题的文本（优先 AssertionError）。"""
    lines = [ln.strip() for ln in traceback_text.strip().splitlines() if ln.strip()]
    if not lines:
        return "no traceback"
    # 断言信息通常在最后一行；异常类型那行次之
    for line in reversed(lines):
        if line.startswith(("AssertionError", "ValueError", "TypeError", "RuntimeError",
                            "KeyError", "IndexError", "AttributeError", "FileNotFoundError",
                            "ImportError", "ModuleNotFoundError", "ZeroDivisionError")):
            return line
    # 没有显式异常名时，最后一行往往是 assert 的表达式或消息
    return lines[-1]


def main(argv: list[str]) -> int:
    verbose = "-v" in argv or "--verbose" in argv
    # top_level_dir 默认取本脚本的上一级（仓库根目录），保证 "tests.test_x" 能导入
    top_dir = Path(__file__).resolve().parent.parent
    for i, arg in enumerate(argv):
        if arg == "--top-dir" and i + 1 < len(argv):
            top_dir = Path(argv[i + 1]).resolve()

    os.chdir(top_dir)  # 让相对路径（示例脚本、数据目录）都基于仓库根
    if str(top_dir) not in sys.path:
        sys.path.insert(0, str(top_dir))

    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(top_dir / "tests"), top_level_dir=str(top_dir))

    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=2 if verbose else 1)
    result = runner.run(suite)

    # 失败与错误在 TextTestResult 里是 (test, traceback字符串) 的列表
    problems: list[tuple[str, str]] = []
    for test, tb in list(result.failures) + list(result.errors):
        problems.append((test.id(), _last_meaningful_line(tb, test.id())))

    for test_id, detail in problems[:MAX_ANNOTATIONS]:
        _emit_annotation(test_id, detail)

    # 完整报告照常打到标准输出，方便在日志里回看上下文
    sys.stdout.write(stream.getvalue())
    print(f"\n{'=' * 60}")
    print(f"共 {result.testsRun} 个用例：失败 {len(result.failures)}，"
          f"错误 {len(result.errors)}，跳过 {len(result.skipped)}")
    if problems:
        print("失败清单：")
        for test_id, detail in problems:
            print(f"  - {test_id}: {detail}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
