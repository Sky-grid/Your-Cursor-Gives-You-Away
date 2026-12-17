"""Optional local menu, using plain input so the Python CLI also works headless."""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = HERE / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def run(cmd):
    subprocess.run([str(v) for v in cmd], cwd=HERE, check=True)


def location(msg):
    return Path(input(msg).strip().strip('"').strip("'")).expanduser().resolve()


def setup():
    if not PY.exists():
        run([sys.executable, "-m", "venv", HERE / ".venv"])
    run([PY, "-m", "pip", "install", "-r", HERE / "requirements.txt"])
    print("\n1  기본 PyTorch 설치 (CPU로 실행 가능)")
    print("2  NVIDIA GPU용 PyTorch를 직접 설치하거나 기존 버전 유지")
    if input("선택 [1/2] ").strip() == "1":
        run([PY, "-m", "pip", "install", "torch"])
    else:
        print(
            "https://pytorch.org/get-started/locally/ 에서 환경에 맞는 빌드를 선택하세요."
        )
        print("설치 명령에서 pip install 앞부분을 다음 명령으로 바꿔 주세요.")
        print("  .\\.venv\\Scripts\\python.exe -m pip install")
    print("설치가 끝나면 2번으로 점검하세요.")


def main():
    while True:
        print("\n=== R25  /  LDA 표준화  /  과제 간 프로브 통일 ===")
        print("1  새 환경 준비 (.venv 생성 및 패키지 설치)")
        print("2  원자료와 설치 점검, 합성 데이터 테스트")
        print("3  새 분석 시작 또는 같은 폴더에서 재개")
        print("4  예전 R25_home_PC 완료 폴더를 읽어 2·3단계 실행 또는 재개")
        print("0  종료")
        choice = input("번호 선택  ").strip()
        if choice == "0":
            return
        if choice == "1":
            setup()
            continue
        if choice not in ("2", "3", "4"):
            continue
        python = PY if PY.is_file() else Path(sys.executable)
        opts = []
        if choice == "4":
            old = location(
                "직접 계산을 마친 기존 폴더 경로 (run_manifest.json과 private가 있는 폴더)  "
            )
            if not (old / "run_manifest.json").is_file():
                print("기존 실행 폴더를 찾지 못했습니다.")
                continue
            opts = ["--reuse", old]
            print("본인이 생성한 신뢰할 수 있는 기존 결과만 사용하세요.")
            if (old / ".venv/Scripts/python.exe").exists() and input(
                "기존 폴더의 Python 환경을 사용하려면 Y  "
            ).strip().upper() == "Y":
                python = old / ".venv/Scripts/python.exe"
        else:
            archive = HERE / "mouseandtouchinput-master.zip"
            if not archive.is_file():
                archive = location("원자료 mouseandtouchinput-master.zip 경로  ")
            if not archive.is_file():
                print("원자료 ZIP을 찾을 수 없습니다.")
                continue
            opts = ["--zip", archive]
            device = (
                input("장치 선택 [auto / cuda / cpu] 기본값 auto  ").strip().lower()
                or "auto"
            )
            if device not in ("cpu", "cuda", "auto", "mps"):
                continue
            opts += ["--device", device]
            if device == "auto" and choice == "3":
                print(
                    "사용 가능한 GPU가 없으면 CPU로 실행합니다. GPU가 필수라면 cuda를 선택하세요."
                )
        print("Python", python)
        if (
            choice != "2"
            and input("실제 분석을 시작하거나 재개하려면 RUN 입력  ").strip() != "RUN"
        ):
            continue
        run(
            [python, "-u", "run_all.py", "--check" if choice == "2" else "--run", *opts]
        )
        if choice != "2":
            print("완료된 결과 파일", HERE / "RESULTS_FOR_PAPER.zip")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n중단했습니다. 같은 방법으로 재개할 수 있습니다.")
    except subprocess.CalledProcessError as exc:
        print("실행이 완료되지 않았습니다. 위 오류 메시지와 logs 폴더를 확인하세요.")
        raise SystemExit(exc.returncode)
