import os, subprocess
def sh(argv):
    r = subprocess.run(argv, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
print("HEAD:", sh(["git", "--no-optional-locks", "log", "--oneline", "-6"]))
print("dallar:", sh(["git", "--no-optional-locks", "branch", "--list"]).replace("\n", " "))
print("en yogun surecler (cpu%, ad):")
print(sh(["ps", "-eo", "pcpu,comm", "--sort=-pcpu"]).splitlines()[0:7].__str__())
for f in ["JYTRON_HANDOFF.md", "JYTRON_LANGUAGE_SPEC_v1_DRAFT.md", "PROGRESS.md", "sonuc/bench_matched.log"]:
    if os.path.exists(f):
        print("==", f, os.path.getsize(f), "bayt")
    else:
        print("==", f, "yok")
if os.path.exists("JYTRON_HANDOFF.md"):
    t = open("JYTRON_HANDOFF.md", encoding="utf-8", errors="replace").read()
    print(t[:3500])
