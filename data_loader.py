'''
このファイルには、主に外部ファイルの書き込みと読み込みを行う関数群が入っています。

'''
import os
import csv
import pickle


def load_data_from_pickle(file_name, use_google_drive=True):
    """
    Google Driveまたはローカルからデータをロードする関数。

    Args:
        file_name (str): ロードするファイル名（拡張子を含む）.
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.

    Returns:
        object: ロードされたデータ。
    """
    if use_google_drive:
        from google.colab import drive # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        print(f"{file_name} を読み込みました。")
        return data
    except FileNotFoundError:
        print(f"Error: ファイル '{file_path}' が見つかりません。")
        return None

def save_data_to_pickle(data, file_name, use_google_drive=True):
    """データをpickleファイルに保存する関数

    Args:
        data (Any): 保存するデータ
        file_name (str): ファイル名（拡張子を含む）
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.
    """
    if use_google_drive:
        from google.colab import drive # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"{file_name} にデータを保存しました。")
    except Exception as e:
        print(f"Error: データの保存に失敗しました - {e}")


def write_data_to_csv(data, output_file="output.csv", fieldnames=None):
    """
    与えられたデータをCSVファイルに書き出す汎用的な関数。

    Args:
        data (list of dict): CSVファイルに書き出すデータ。各辞書は1行を表す。
        output_file (str): 出力するCSVファイル名（デフォルトは "output.csv"）。
        fieldnames (list, optional): CSVファイルのヘッダー。Noneの場合、dataの最初の要素からキーを取得。
    """
    if not data:
        print("データが空です。CSVファイルは作成されません。")
        return

    if fieldnames is None:
        fieldnames = data[0].keys()  # 最初の辞書からヘッダーを取得

    try:
        with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()  # ヘッダーを書き込む
            writer.writerows(data)  # データを書き込む
        print(f"データを '{output_file}' に保存しました。")
    except Exception as e:
        print(f"CSVファイルへの書き込みエラー: {e}")

