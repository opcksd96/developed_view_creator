'''
このファイルには、主に外部ファイルの書き込みと読み込みを行う関数群が入っています。

'''
import csv
import json
import os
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
        from google.colab import drive  # type: ignore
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
        from google.colab import drive  # type: ignore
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


def load_data_from_csv(file_name, use_google_drive=True):
    """
    Google DriveまたはローカルからCSVファイルをロードする関数。

    Args:
        file_name (str): ロードするファイル名（拡張子を含む）.
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.

    Returns:
        list of dict:   CSVファイルからロードされたデータ。各辞書は1行を表す。
                        エラーが発生した場合はNoneを返す。
    """
    if use_google_drive:
        from google.colab import drive  # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'r', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            data = list(reader)  # CSVの各行を辞書としてリストに格納
        print(f"{file_name} を読み込みました。")
        return data
    except FileNotFoundError:
        print(f"Error: ファイル '{file_path}' が見つかりません。")
        return None
    except Exception as e:
        print(f"CSVファイルの読み込みエラー: {e}")
        return None


def save_data_to_csv(data, file_name, fieldnames=None, use_google_drive=True):
    """データをCSVファイルに保存する関数

    Args:
        data (list of dict): 保存するデータ (各辞書がCSVの1行に対応)
        file_name (str): ファイル名（拡張子を含む）
        fieldnames (list, optional): CSVヘッダー。指定しない場合はdataの最初の要素のキーを使用
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.
    """
    if use_google_drive:
        from google.colab import drive  # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'w', newline='', encoding='utf-8') as csvfile:
            if not data:
                print("データが空です。CSVファイルは作成されません。")
                return

            if fieldnames is None:
                fieldnames = data[0].keys()

            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)
        print(f"{file_name} にデータを保存しました。")
    except Exception as e:
        print(f"Error: データの保存に失敗しました - {e}")


def load_data_from_json(file_name, use_google_drive=True):
    """
    Google DriveまたはローカルからJSONファイルをロードする関数。

    Args:
        file_name (str): ロードするファイル名（拡張子を含む）.
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.

    Returns:
        object: ロードされたデータ。
                エラーが発生した場合はNoneを返す。
    """
    if use_google_drive:
        from google.colab import drive  # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"{file_name} を読み込みました。")
        return data
    except FileNotFoundError:
        print(f"Error: ファイル '{file_path}' が見つかりません。")
        return None
    except json.JSONDecodeError:
        print(f"Error: ファイル '{file_path}' は有効なJSONファイルではありません。")
        return None
    except Exception as e:
        print(f"JSONファイルの読み込みエラー: {e}")
        return None


def save_data_to_json(data, file_name, use_google_drive=True):
    """データをJSONファイルに保存する関数

    Args:
        data (Any): 保存するデータ
        file_name (str): ファイル名（拡張子を含む）
        use_google_drive (bool, optional): Google Driveを使用するかどうか。Defaults to True.
    """
    if use_google_drive:
        from google.colab import drive  # type: ignore
        try:  # すでにマウントされている場合はスキップ
            drive.mount('/content/drive', force_remount=False)
        except ValueError:
            pass
        file_path = os.path.join('/content/drive/MyDrive', file_name)
    else:
        file_path = file_name

    try:
        with open(file_path, 'w', encoding='utf-8') as json_file:
            json.dump(data, json_file, ensure_ascii=False, indent=4)
        print(f"{file_name} にデータを保存しました。")
    except Exception as e:
        print(f"Error: データの保存に失敗しました - {e}")
