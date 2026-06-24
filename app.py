import streamlit as st
import pandas as pd
import tensorflow
from tensorflow.keras.models import load_model
import pickle
st.title("Passenger survival chance in the titanic journey")
pclass=st.slider('Enter the passenger class for user',1,3)
sex=st.selectbox('Gender',['male','female'])
sibsp=st.slider('Enter passenger sibling and spouse',1,8)
parch=st.slider('Enter passenger parent and child',0,6)
fare=st.number_input('Enter the fare of the passenger')
embarked=st.selectbox('Enter the station',['Queensland','Cheboung','Southamton'])

data=pd.DataFrame([{'Pclass':pclass,'Sex':sex,'SibSp':sibsp,'Parch':parch,'Fare':fare,'Embarked':embarked}])

model=load_model('model.h5')

with open('label_encoder.pkl','rb') as file:
    label=pickle.load(file)
with open('onehot_encoder.pkl','rb') as file:
    onehot=pickle.load(file)
with open('scale.pkl','rb') as file:
    scale=pickle.load(file)

data['Sex']=label.transform(data['Sex'])
embarked=onehot.transform(data[['Embarked']])

embarked=pd.DataFrame(embarked,columns=onehot.get_feature_names_out())

data=pd.concat([data.drop(columns=['Embarked']),embarked],axis=1)

data[['Pclass','SibSp','Parch','Fare']]=scale.transform(data[['Pclass','SibSp','Parch','Fare']])

y=model.predict(data)

y=y[0][0]

def Chance(y):
    if y >0.5:
        return 'Survived'
    else:
        return 'not survived'
    
if st.button('predict survival chance'):
    st.write('Probality of survival chance', y)
    st.write(Chance(y))



