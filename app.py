import streamlit as st
import tensorflow as tf
import numpy as np

#Load the saved AI model
model=tf.keras.models.load_model("employee_hiring_model.keras")

#Application Title
st.title("Employee Hiring Prediction System")
st.write("Enter employee details below.")

#Input box for Years of experience
experience=st.number_input("Years of Experience",min_value=0,max_value=50)

#Input box for Interview score
interview=st.number_input("Interview Score",min_value=0,max_value=100)

#Input box for Communication Score
communication=st.number_input("Communication Score",min_value=0,max_value=100)

#Predict Button
if st.button("Predict"):
    #Store the users input inside a numpy array
    employee=np.array([[experience,interview,communication]])
    #Ask the AImodel to make a prediction
    prediction=model.predict(employee)
    #Display the prediction probability
    st.write("Prediction Probability")
    st.write(prediction)

    #Display final prediction
    if prediction[0][0]>=0.5:
        st.success("Prediction: Hire")
    else:
        st.error("Prediction: Reject")    