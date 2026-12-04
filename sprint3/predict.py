from pathlib import Path
import joblib
import pandas as pd

# Locate the models folder
models_dir = Path(__file__).parent / "models"

# Load the trained model and preprocessing objects
model = joblib.load(models_dir / "ocsvm_best.joblib")
encoder = joblib.load(models_dir / "type_encoder.joblib")
scaler = joblib.load(models_dir / "scaler.joblib")

print("Model and preprocessing objects loaded successfully!") 
def prepare_input(machine_type, air_temp, process_temp,
                  rotational_speed, torque, tool_wear):

    # Create a DataFrame from the six raw inputs
    data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    # Feature engineering
    data["Temperature difference [K]"] = (
        data["Process temperature [K]"] -
        data["Air temperature [K]"]
    )

    data["Power proxy"] = (
        data["Torque [Nm]"] *
        data["Rotational speed [rpm]"]
    )

    return data  
sample = prepare_input("M", 300, 310, 1500, 40, 100)
print(sample) 
def preprocess_input(data):

    # Encode the machine Type
    encoded = encoder.transform(data[["Type"]])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(["Type"])
    )

    # Remove Type from the original data
    numerical_data = data.drop(columns=["Type"]).copy()

    # Scale numerical features using the training scaler
    numerical_features = scaler.feature_names_in_.tolist()

    numerical_data[numerical_features] = scaler.transform(
        numerical_data[numerical_features]
    )

    # Combine numerical and encoded features
    processed_data = pd.concat(
        [numerical_data, encoded_df],
        axis=1
    )

    # Ensure the exact feature order used during training
    feature_order = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Temperature difference [K]",
        "Power proxy",
        "Type_L",
        "Type_M",
        "Type_H"
    ]

    return processed_data[feature_order] 
processed_sample = preprocess_input(sample)

print(processed_sample)
print("Shape:", processed_sample.shape)  
from pathlib import Path
import joblib
import pandas as pd

# Locate the models folder
models_dir = Path(__file__).parent / "models"

# Load the trained model and preprocessing objects
model = joblib.load(models_dir / "ocsvm_best.joblib")
encoder = joblib.load(models_dir / "type_encoder.joblib")
scaler = joblib.load(models_dir / "scaler.joblib")

print("Model and preprocessing objects loaded successfully!") 
def prepare_input(machine_type, air_temp, process_temp,
                  rotational_speed, torque, tool_wear):

    # Create a DataFrame from the six raw inputs
    data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }])

    # Feature engineering
    data["Temperature difference [K]"] = (
        data["Process temperature [K]"] -
        data["Air temperature [K]"]
    )

    data["Power proxy"] = (
        data["Torque [Nm]"] *
        data["Rotational speed [rpm]"]
    )

    return data  
sample = prepare_input("M", 300, 310, 1500, 40, 100)

print(sample) 
def preprocess_input(data):

    # Encode the machine Type
    encoded = encoder.transform(data[["Type"]])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(["Type"])
    )

    # Remove Type from the original data
    numerical_data = data.drop(columns=["Type"]).copy()

    # Scale numerical features using the training scaler
    numerical_features = scaler.feature_names_in_.tolist()

    numerical_data[numerical_features] = scaler.transform(
        numerical_data[numerical_features]
    )

    # Combine numerical and encoded features
    processed_data = pd.concat(
        [numerical_data, encoded_df],
        axis=1
    )

    # Ensure the exact feature order used during training
    feature_order = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
        "Temperature difference [K]",
        "Power proxy",
        "Type_L",
        "Type_M",
        "Type_H"
    ]

    return processed_data[feature_order] 
processed_sample = preprocess_input(sample)

print(processed_sample)
print("Shape:", processed_sample.shape)  
def predict_machine(processed_data, raw_data):

    # Get the SVM decision value
    decision = model.decision_function(processed_data.to_numpy())[0]

    # Higher anomaly score means more anomalous
    anomaly_score = float(-decision)

    # Classify the machine
    prediction = "Inspect" if decision < 0 else "Normal"

    # Numerical features only
    numerical_features = scaler.feature_names_in_.tolist()

    # Calculate absolute standardized deviations
    deviations = []

    for feature in numerical_features:

        deviation_score = abs(float(processed_data[feature].iloc[0]))

        deviations.append({
            "feature": feature,
            "value": float(raw_data[feature].iloc[0]),
            "deviation_score": round(deviation_score, 3)
        })

    # Sort from most deviating to least deviating
    deviations.sort(
        key=lambda item: item["deviation_score"],
        reverse=True
    )

    # Keep the three most deviating features
    top_deviations = deviations[:3]

    return {
        "prediction": prediction,
        "anomaly_score": round(anomaly_score, 4),
        "top_deviations": top_deviations
    } 
result = predict_machine(processed_sample, sample)

print("\nPrediction result:")
print(result)