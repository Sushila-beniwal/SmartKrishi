from flask import Flask,request,render_template
import numpy as np
import pandas
#import sklearn
import tensorflow
import pickle
from PIL import Image
import os
from werkzeug.utils import secure_filename


from keras.models import load_model
import tensorflow as tf




model = pickle.load(open('model.pkl','rb'))
sc = pickle.load(open('standscaler.pkl','rb'))
mx = pickle.load(open('minmaxscaler.pkl','rb'))

disease_model  = load_model('disease_model.h5')
# labels = {0:'Early_Blight',1:'Healthy', 2: 'Late_Blight'}
class_name = ['Early_Blight', 'Healthy', 'Late_Blight']

app = Flask(__name__)

@app.route('/')
def index():
    return render_template("home.html", title="Home")

@app.route('/crop_recommend', methods=['GET' , 'POST'])
def crop_recommend():
    return render_template("crop_recommend.html")

@app.route('/crop_recommendation', methods=['GET' , 'POST'])
def crop_recommendation():
    N = request.form['Nitrogen']
    P = request.form['Phosporus']
    K = request.form['Potassium']
    temp = request.form['Temperature']
    humidity = request.form['Humidity']
    ph = request.form['pH']
    rainfall = request.form['Rainfall']

   
    feature_list = [N, P, K, temp, humidity, ph, rainfall]
    single_pred = np.array(feature_list).reshape(1, -1)

    mx_features = mx.transform(single_pred)
    sc_mx_features = sc.transform(mx_features)
    prediction = model.predict(sc_mx_features)

    crop_dict = {1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut", 6: "Papaya", 7: "Orange",
                 8: "Apple", 9: "Muskmelon", 10: "Watermelon", 11: "Grapes", 12: "Mango", 13: "Banana",
                 14: "Pomegranate", 15: "Lentil", 16: "Blackgram", 17: "Mungbean", 18: "Mothbeans",
                 19: "Pigeonpeas", 20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"}

    if prediction[0] in crop_dict:
        crop = crop_dict[prediction[0]]
        result = "{} is the best crop to be cultivated right there".format(crop)
    else:
        result = "Sorry, we could not determine the best crop to be cultivated with the provided data."
    return render_template('crop_recommend.html',result = result)

    

def getResult(image_path):
    img = tf.keras.utils.load_img(image_path, target_size=(256,256))
    x = tf.keras.utils.img_to_array(img)
    x = x.astype('float32') / 255.
    x = np.expand_dims(x, axis=0)
    predictions = disease_model.predict(x)[0]
    return predictions

@app.route('/Disease_detection')
def Disease_detection():
    # Your logic here
    return render_template('disease_detection.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            return "No file part", 400
        f = request.files['file']
        if f.filename == '':
            return "No selected file", 400
        # Specify the directory where you want to save the uploaded file
        target_directory = r'D:\ML_projects\Smart_Krishi\PLD_3_Classes_256\Testing'
        
        # Create the full file path
        file_path = os.path.join(target_directory, secure_filename(f.filename))
        
        # Save the file
        f.save(file_path)
        
        # Get predictions
        predictions = getResult(file_path)
        
        predicted_label = class_name[np.argmax(predictions)]
        
        return str(predicted_label)
    return None

@app.route('/price_forecasting')
def price_forecasting():
    # Your logic here
    return render_template('commodity_price_forecasting.html')

if __name__ == "__main__":
    app.run(debug=True)