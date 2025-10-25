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

# Ánh xạ dự đoán thành tiếng Việt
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
    language = 'vi'  # Giá trị mặc định là tiếng Việt
    model_choice = 'naive_bayes'  # Mặc định là Naive Bayes
    file_results = []

    if request.method == 'POST':
        # Nếu tệp được tải lên
        if 'file' in request.files and request.files['file'].filename != '':
            uploaded_file = request.files['file']
            try:
                # Đọc nội dung tệp
                comments = uploaded_file.read().decode('utf-8').splitlines()

                # Xử lý từng bình luận trong tệp
                model = naive_bayes_model if request.form.get('model') == 'naive_bayes' else logistic_model
                for comment in comments:
                    if request.form.get('language') == 'vi':
                        translated_comment = translator.translate(comment, src='vi', dest='en').text
                        input_tfidf = vectorizer.transform([translated_comment])
                    else:
                        input_tfidf = vectorizer.transform([comment])

                    prediction = model.predict(input_tfidf)[0]
                    prediction_text = prediction_mapping.get(prediction, "Không xác định")
                    file_results.append({'comment': comment, 'prediction': prediction_text})
            except Exception as e:
                return f"Đã xảy ra lỗi trong quá trình xử lý tệp: {str(e)}", 500

        # Nếu nhập văn bản
        elif 'user_input' in request.form:
            user_input = request.form['user_input']
            language = request.form['language']
            model_choice = request.form['model']

            try:
                # Dịch văn bản sang tiếng Anh nếu ngôn ngữ là tiếng Việt
                if language == 'vi':
                    translated_text = translator.translate(user_input, src='vi', dest='en').text
                    input_tfidf = vectorizer.transform([translated_text])
                else:
                    translated_text = translator.translate(user_input, src='en', dest='vi').text
                    input_tfidf = vectorizer.transform([user_input])

                # Chọn mô hình dựa vào lựa chọn của người dùng
                model = naive_bayes_model if model_choice == 'naive_bayes' else logistic_model
                prediction = model.predict(input_tfidf)[0]

                # Ánh xạ dự đoán thành tiếng Việt
                prediction = prediction_mapping.get(prediction, "Không xác định")

            except Exception as e:
                return f"Đã xảy ra lỗi trong quá trình dự đoán: {str(e)}", 500

    return render_template('index.html', prediction=prediction, user_input=user_input,
                           translated_text=translated_text, language=language, model_choice=model_choice,
                           file_results=file_results)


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


# Chạy ứng dụng
if __name__ == '__main__':
    app.run(debug=True)
