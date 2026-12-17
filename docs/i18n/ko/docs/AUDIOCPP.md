# 선택형 audio.cpp 백엔드

기본값은 권장 자동 선택입니다. [audio.cpp](https://github.com/0xShug0/audio.cpp)를 설치하면 만들기 화면에서 모델을 작업별로 고를 수 있습니다. 서비스가 유휴 상태일 때 모델을 선택하고 재시작을 확인하세요. 한 번에 한 모델을 불러옵니다.

| 작업 | 예시 | 입력과 설정 |
| --- | --- | --- |
| 음악 | Flash Q4 | 설명, 모델에서 지원하는 가사, 샘플링과 스트리밍 |
| 음성 합성 | Supertonic 3 | 읽을 글, 목소리, 말하기 속도, 추론 단계 |
| 효과음 | MOSS-SoundEffect v2 | 소리 설명, 제외할 소리, 단계, 가이던스, 길이 |

초안은 작업별로 유지하며 라이브러리와 내보내기 기능을 공유합니다. 출력은 48 kHz 스테레오로 변환합니다. 커버, LoRA, 악보 편집, 구간 재생성은 해당 기본 모델을 선택하세요. 전사, 음원 분리와 음성 복제는 이 어댑터에서 지원하지 않습니다.

## 데스크톱 설정

Apple Silicon에서는 Metal 엔진을, Windows와 Linux에서는 CPU 엔진을 제공합니다. CUDA 호환 빌드는 별도로 설치할 수 있습니다. 앱에 포함된 SHA-256으로 엔진을 검증합니다. 엔진과 가중치에는 별도의 라이선스가 적용됩니다. [모델 패키지와 라이선스](../../../catalog/models.md)

[모델 안내](MODELS.md)에 따라 카드에서 설치하세요. 용량을 알면 합계를 표시하고 나머지는 다운로드를 시작할 때 확인합니다. 실패하면 Hugging Face 접근 권한을 확인하고 다시 시도하세요. 직접 빌드하려면 다음 단계를 따르세요.

## 소스에서 설치

Python 3.11 이상, Git, CMake 3.20 이상, Ninja와 GPU용 C++ 개발 환경이 필요합니다. 프로젝트 루트에서 `--models` 값을 설정에 표시된 모델 폴더로 바꾸세요. NVIDIA에서는 CUDA 개발 도구를 설치하고 `metal`을 `cuda`로 바꾸세요. 모델 라이선스와 [다운로드 크기](../../../../src/tools/audiocpp/catalog.json)를 확인하고 필요한 `--add`만 남기세요.

~~~sh
python3 src/tools/audiocpp/install.py --backend metal --models "$HOME/Downloads/ace_music_weights" --add flash-q4 --add supertonic --add moss-sfx
~~~

설치 도구는 [고정 커밋](https://github.com/0xShug0/audio.cpp/commit/97ec89001d49c9b51e4f15d659e5175195c04af7)을 빌드하고 모델의 SHA-256을 검사하며 기존 설정을 유지합니다. Flash는 `flash-q8`과 `flash-f16`도 제공합니다. Supertonic은 CPU를 사용합니다. [Flash 패치](../../../../src/tools/audiocpp/natural-duration.patch)는 길이가 비어 있으면 모델이 곡 길이를 계획하고 종료 토큰까지 생성하도록 합니다. 이 기능이 없는 빌드에서는 Flash 길이를 직접 지정해야 합니다. 다른 모델은 각자의 기본값을 사용합니다.

## 업데이트 및 복원

`COMMIT`에 신뢰할 수 있는 업스트림 커밋의 전체 40자 해시를 지정하세요. 빌드 시 외부 코드가 실행됩니다. 앱은 이 엔진을 자동으로 업데이트하지 않습니다.

~~~sh
python3 src/tools/audiocpp/install.py --backend metal --revision "$COMMIT"
~~~

각 버전은 `~/.local/share/acemusic/audiocpp/<앞 12자>`에 별도로 설치됩니다. 설정의 고급 항목에서 추론 백엔드를 **audio.cpp**로 선택하고 **audio.cpp 버전**을 펼치세요. 빌드와 모델을 선택한 후 저장하고 서비스를 다시 시작하세요. 권장 버전으로 복원하려면 `97ec89001d49`를 선택하세요. 같은 커밋으로 다른 구성을 만들려면 `--build-id`를 지정하세요. 선택한 빌드는 모델, 장치, `/v1/models?include_params=true`와 생성 API를 지원해야 합니다. 표시되는 설정은 버전에 따라 달라집니다.

## 호환 모델 추가

모델 폴더에 `audio.cpp/<id>.json`을 만드세요. ID에는 영문자, 숫자, 하이픈, 밑줄을 1~64자 사용합니다. GGUF 파일이나 모델 폴더를 설정 파일 기준 상대 경로 또는 절대 경로로 지정하세요. 빌드할 때 `--families`에 업스트림 모델 계열 ID를 쉼표로 구분해 지정할 수 있습니다.

~~~json
{
  "family": "moss_soundeffect",
  "kind": "sfx",
  "backend": "metal",
  "path": "moss-soundeffect-v2-q8_0.gguf"
}
~~~

`kind`에는 `music`, `tts`, `sfx` 중 하나를, `mode`에는 `offline`(기본값) 또는 `streaming`을 사용합니다. 여러 작업을 지원하는 모델은 작업별로 설정을 만드세요. 텍스트 입력으로 오디오를 생성하는 모델만 지원합니다. 화면에는 검증된 설정만 표시하며 고유한 입력 형식에는 별도 구현이 필요합니다.

## CLI와 API

~~~sh
acemusic serve --models "$HOME/Downloads/ace_music_weights" --audiocpp flash-q4
~~~

`--audiocpp-version ID`로 빌드를 선택합니다. 시작 옵션으로 모델을 지정하면 화면에서 전환할 수 없습니다. `ACEMUSIC_AUDIOCPP_SERVER`에 신뢰하는 실행 파일의 절대 경로를 지정하면 해당 버전이 우선합니다. `GET /api/info`의 `audio_kind`와 `audiocpp_fields`로 지원 기능을 확인하세요. `moss-sfx` 실행 중 `POST /api/sessions`에 보낼 예시입니다.

~~~json
{"caption":"Rain on a wooden roof","audiocpp_options":{"num_steps":100,"negative_prompt":"voices"}}
~~~

서비스가 전용 자식 프로세스를 관리합니다. 스트리밍 설정에서는 재생을 꺼도 데이터를 나누어 받습니다. 일시 정지하면 자식 프로세스가 종료됩니다. 재개할 때 같은 시드로 다시 계산한 뒤 기존 샘플이 일치할 때만 이어 씁니다. 결과가 달라지면 새로 생성하세요.
