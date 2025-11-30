使い方:


  コマンドプロンプト（またはターミナル）で、このプロジェクトのディレクトリ (C:\Users\user\Downloads\smp)
  に移動し、以下のようにコマンドを実行します。


   1. MIDIファイルの統計情報を解析する:

   1     python main.py analyze

      （./midi/ ディレクトリ内のファイルを解析します）


   2. 単純なマルコフ連鎖で新しい曲を5つ生成する:

   1     python main.py train-markov

      （学習後、markov_output_1.mid ～ markov_output_5.mid が生成されます）

   3. 高度なTransformerモデル（GPT-2）を学習させる:


   1     python main.py train-transformer

      （学習には時間がかかります。モデルは ./model_output/ に保存されます）

   4. 学習済みTransformerモデルから新しい曲を生成する:


   1     python main.py generate --output my_new_song.mid

      （./model_output/ に保存されたモデルを読み込み、my_new_song.mid という名前でファイルが生成されます）

  各コマンドには、--midi_dir や --output などのオプションを追加して、動作を細かく調整することも可能です。


  何かご不明な点があれば、お気軽にご質問ください。