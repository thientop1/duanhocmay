from flask import Flask, render_template, request, jsonify
import joblib
import os
from googletrans import Translator

app = Flask(__name__)

# Định nghĩa đường dẫn đến thư mục hiện tại
current_dir = os.path.dirname(os.path.abspath(__file__))

# Tải các mô hình và vectorizer đã lưu
naive_bayes_model = joblib.load(os.path.join(current_dir, 'naive_bayes_model.pkl'))
logistic_model = joblib.load(os.path.join(current_dir, 'logistic_regression_model.pkl'))
vectorizer = joblib.load(os.path.join(current_dir, 'vectorizer.pkl'))

# Khởi tạo Translator
translator = Translator()

# Ánh xạ dự đoán sang tiếng Việt
prediction_mapping = {
    'not_cyberbullying': 'Không xúc phạm',
    'other_cyberbullying': 'Xúc phạm',
    'religion': 'Xúc phạm tôn giáo',
    'age': 'Xúc phạm tuổi',
    'gender': 'Xúc phạm giới tính',
    'ethnicity': 'Xúc phạm dân tộc',
}


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    user_input = ""
    translated_text = ""
    language = 'vi'  # mặc định tiếng Việt
    model_choice = 'naive_bayes'
    file_results = []

    if request.method == 'POST':
        # Nếu người dùng tải tệp
        if 'file' in request.files and request.files['file'].filename != '':
            uploaded_file = request.files['file']
            try:
                # Đọc nội dung tệp (bỏ qua lỗi mã hóa)
                comments = uploaded_file.read().decode('utf-8', errors='ignore').splitlines()

                # Chọn mô hình
                model = naive_bayes_model if request.form.get('model') == 'naive_bayes' else logistic_model

                for comment in comments:
                    comment = comment.strip()
                    if not comment:
                        continue  # bỏ qua dòng trống

                    try:
                        # Dịch sang tiếng Anh nếu là tiếng Việt
                        if request.form.get('language') == 'vi':
                            translated_comment = translator.translate(comment, src='vi', dest='en').text
                            input_tfidf = vectorizer.transform([translated_comment])
                        else:
                            input_tfidf = vectorizer.transform([comment])

                        # Dự đoán
                        prediction = model.predict(input_tfidf)[0]
                        prediction_text = prediction_mapping.get(prediction, "Không xác định")

                        # Lưu kết quả từng dòng
                        file_results.append({'comment': comment, 'prediction': prediction_text})

                    except Exception as e:
                        # Nếu 1 dòng lỗi dịch, không làm hỏng toàn bộ file
                        file_results.append({'comment': comment, 'prediction': f"Lỗi xử lý: {str(e)}"})

            except Exception as e:
                return f"❌ Đã xảy ra lỗi khi đọc tệp: {str(e)}", 500

        # Nếu người dùng nhập văn bản thủ công
        elif 'user_input' in request.form:
            user_input = request.form['user_input']
            language = request.form['language']
            model_choice = request.form['model']

            try:
                if language == 'vi':
                    translated_text = translator.translate(user_input, src='vi', dest='en').text
                    input_tfidf = vectorizer.transform([translated_text])
                else:
                    translated_text = translator.translate(user_input, src='en', dest='vi').text
                    input_tfidf = vectorizer.transform([user_input])

                model = naive_bayes_model if model_choice == 'naive_bayes' else logistic_model
                prediction = model.predict(input_tfidf)[0]
                prediction = prediction_mapping.get(prediction, "Không xác định")

            except Exception as e:
                return f"❌ Đã xảy ra lỗi trong quá trình dự đoán: {str(e)}", 500

    return render_template('index.html', prediction=prediction, user_input=user_input,
                           translated_text=translated_text, language=language,
                           model_choice=model_choice, file_results=file_results)


@app.route('/translate', methods=['POST'])
def translate():
    user_input = request.json.get('user_input', '')
    if user_input.strip():
        try:
            translated_text = translator.translate(user_input, src='vi', dest='en').text
            return jsonify({'translated_text': translated_text})
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    return jsonify({'translated_text': "Bạn chưa nhập bình luận"}), 400


if __name__ == '__main__':
    app.run(debug=True)
