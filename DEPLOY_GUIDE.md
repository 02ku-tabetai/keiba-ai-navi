# 📱 スマホアプリ化・クラウド公開ガイド（Streamlit Community Cloud）

自宅PCで取得した最新オッズ・AI予想・過去実績を、**外出先のスマホ（iPhone / Android）からホーム画面アイコンでアプリのように開ける**ようにするための手順書です。

---

## 1. クラウド共有用ファイル構成（自動整理済み）

`.gitignore` により、**数百件の過去キャッシュJSONやHTML・秘密設定は GitHub に上げない安全設計**になっています。クラウド公開時に必要なのは以下の軽量ファイル群だけです：

- **アプリ本体**: `app.py`, `betting_engine.py`, `requirements.txt`, `packages.txt`, `.streamlit/config.toml`
- **学習済みAI・補正・騎手統計**: `model_win.txt`, `model_top3.txt`, `model_rank.txt`, `calibration_params.json`, `jockey_stats.json`
- **画面表示用データ**: `latest_race.json`, `race_list.json`, `performance_summary.json`, `ai_history.json`

> 💡 **ローカルと全く同じ推論結果**: `jockey_stats.json`（約9KB）を同梱しているため、過去3年キャッシュを持たないクラウド上でも、自宅PCと完全に同一のAI確率・買い目が表示されます。

---

## 2. GitHub へアップロードする手順（初回のみ）

1. [GitHub](https://github.com) で新しいリポジトリを作成します（例：`keiba-ai-navi`、**Private でも Public でも可**）。
2. Git をインストールしていない場合は [Git for Windows](https://git-scm.com/download/win) をインストールし、PowerShell で以下を実行します：

```powershell
cd C:\keiba_app
git init
git add app.py betting_engine.py requirements.txt packages.txt .gitignore .streamlit/config.toml
git add model_win.txt model_top3.txt model_rank.txt calibration_params.json jockey_stats.json
git add latest_race.json race_list.json performance_summary.json ai_history.json DEPLOY_GUIDE.md sync_cloud.bat
git commit -m "Initial mobile cloud setup"
git branch -M main
git remote add origin https://github.com/<あなたのGitHubユーザー名>/keiba-ai-navi.git
git push -u origin main
```

---

## 3. Streamlit Community Cloud で公開する手順（無料）

1. [Streamlit Community Cloud](https://share.streamlit.io/) にアクセスし、GitHub アカウントでログインします。
2. 右上の **「Create app」**（または **「New app」**）→ **「Yup, I have an app」** をクリックします。
3. 以下を選択して **「Deploy!」** を押します（約1〜2分で起動します）：
   - **Repository**: `<あなたのGitHubユーザー名>/keiba-ai-navi`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. 発行された URL（例：`https://keiba-ai-navi-xxxx.streamlit.app`）がスマホ・友人共有用のアプリURLになります！
   - クラウド環境では自動的に **`☁️ モバイル閲覧モード`** になり、安全に予想・買い目・実績タブを閲覧できます（スクレイピング用ボタンは自動非表示）。

---

## 4. スマホの「ホーム画面に追加」でアプリ化する手順

発行された URL をスマホで開いたら、ホーム画面にアイコンを追加すると **専用アプリのようにワンタップで開けます**。

### iPhone（Safari）
1. **Safari** で公開URLを開きます。
2. 画面下の共有アイコン（`□` に上矢印 `↑`）をタップします。
3. **「ホーム画面に追加」** → 右上の **「追加」** をタップします。

### Android（Chrome）
1. **Chrome** で公開URLを開きます。
2. 右上のメニュー（`⋮`）をタップします。
3. **「ホーム画面に追加」**（または **「アプリをインストール」**）をタップします。

---

## 5. 週末の最新レース反映方法（PC → スマホ同期）

1. 週末に PC のアプリ（または `python fetch_race.py`）で最新オッズ・馬体重を取得すると、`latest_race.json` が更新されます。
2. フォルダ内の **`sync_cloud.bat`** をダブルクリック（または以下のコマンドを実行）すると、軽量 JSON だけが GitHub へ送られ、**数十秒でスマホ側の表示も最新化**されます：

```powershell
cd C:\keiba_app
git add latest_race.json race_list.json performance_summary.json ai_history.json calibration_params.json jockey_stats.json model_win.txt model_top3.txt model_rank.txt
git commit -m "Update race odds"
git push
```
