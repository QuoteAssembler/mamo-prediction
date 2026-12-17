# mamo-prediction
Репозеторий для соревнования в kaggle

Для работы требуется 3.8.10 версия python и pyenv

Чтобы проверить свою версию python: python --version

Установка pyenv: 
curl https://pyenv.run | bash

Настройка .bashrc: 

echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc

echo '[[ -d $PYENV_ROOT/bin ]] && export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc

echo 'eval "$(pyenv init - bash)"' >> ~/.bashrc

Проверяем версию:
pyenv --version

Устанавливаем 3.8.10:
pyenv install 3.8.10

Проверяем установку:
pyenv versions



ИНструкция для воспроизведения результатов на Linux (Ubuntu) через терминал:

1.Создайте в директории папку, где позже будет клонирован репозиторий (mkdir [название папки])

2.git clone https://github.com/QuoteAssembler/mamo-prediction.git

3.cd  [папка с шага 1]/mamo-prediction/

4.~/.pyenv/versions/3.8.10/bin/python -m venv venv

5.source venv/bin/activate

6.pip install -r requirements.txt

7.python3 solution.py

Код создаёт в директории два csv файла (submission и validation)
