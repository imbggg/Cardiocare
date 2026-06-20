CardioCare

실행 환경
- Python 3.14

Github 저장소

git clone https://github.com/imbggg/CardioCare.git

cd Cardiocare

pip install -r requirements.txt

python src/train.py

python src/monitor.py

python -m unittest discover tests

docker build -t cardiocare .
docker run cardiocare

재현성
`random_state=42`로 랜덤 시드 고정
`requirements.txt`에 라이브러리 버전 고정

CI
Github Actions를 이용해서 Push 시 자동으로 unittest를 실행합니다