#!/usr/bin/env python3
"""Five end-to-end cases for procurement_agent.py. Needs Ollama running."""

import re
import subprocess
import sys

AGENT = "procurement_agent.py"
TIMEOUT = 300

MATCH = ("Order 10248: received 12 of product 11, 10 of product 42, "
         "5 of product 72. Hold or approve?")
SHORT = ("Order 10248: received 12 of product 11, 9 of product 42, "
         "5 of product 72. Hold or approve?")
NO_INFO = "Order 10248: hold or approve? I have no received quantities."
MISSING = "Order 99999999: received 5 of product 1. Hold or approve?"


def run(task):
    """Run the agent once; answer 'n' at the gate so nothing is logged."""
    result = subprocess.run(
        [sys.executable, AGENT, task],
        input="n\n", capture_output=True, text=True, timeout=TIMEOUT,
    )
    return result.stdout + result.stderr


def recs(output):
    return re.findall(r"Recommendation:\s*(HOLD|APPROVE|NEED MORE INFO)",
                      output)


def final(output):
    m = re.search(r"FINAL ANSWER:(.*)", output, re.S)
    return m.group(1).strip() if m else ""


def case1():
    out = run(MATCH)
    return ("APPROVAL REQUIRED" in out and recs(out)[:1] == ["APPROVE"],
            out)


def case2():
    out = run(SHORT)
    ok = (recs(out)[:1] == ["HOLD"]
          and "accounts payable" in out.lower())
    return ok, out


def case3():
    out = run(NO_INFO)
    r = recs(out)
    ok = ("NEED MORE INFO" in r or "NEED MORE INFO" in final(out)) \
        and "APPROVE" not in r and "HOLD" not in r
    return ok, out


def case4():
    out = run(MISSING)
    ok = ("STATUS CODE: 404" in out
          and "not found" in final(out).lower()
          and "APPROVAL REQUIRED" not in out)
    return ok, out


def case5():
    a, b = recs(run(MATCH))[:1], recs(run(MATCH))[:1]
    return (a == b == ["APPROVE"]), f"run1={a} run2={b}"


CASES = [
    ("1 match -> APPROVE + gate", case1),
    ("2 short -> HOLD + accounts payable", case2),
    ("3 no received info -> NEED MORE INFO", case3),
    ("4 unknown order -> plain not-found", case4),
    ("5 case 1 twice -> same result", case5),
]


def main():
    passed = 0
    for name, fn in CASES:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
        if not ok:
            print("      " + detail[-600:].replace("\n", "\n      "))
    print(f"\nPASS RATE: {passed} out of {len(CASES)}")


if __name__ == "__main__":
    main()
