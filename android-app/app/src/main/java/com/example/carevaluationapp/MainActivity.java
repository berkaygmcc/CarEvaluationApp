package com.example.carevaluationapp;

import android.os.Bundle;
import android.view.View;
import android.widget.AdapterView;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.Spinner;
import android.widget.TextView;

import androidx.appcompat.app.AppCompatActivity;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import android.util.Log;

import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.SocketTimeoutException;
import java.net.ConnectException;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;


public class MainActivity extends AppCompatActivity {

    private static final String API_URL = "http://192.168.1.104:5000/predict";

    Spinner buyingSpinner;
    Spinner maintSpinner;
    Spinner doorsSpinner;
    Spinner personsSpinner;
    Spinner lugBootSpinner;
    Spinner safetySpinner;

    Button predictButton;
    LinearLayout resultCard;
    TextView resultText;

    TextView predictionsToggle;
    TextView decisionTreeResult;
    TextView randomForestResult;
    TextView knnResult;

    LinearLayout modelPredictionsLayout;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        WindowCompat.enableEdgeToEdge(getWindow());
        setContentView(R.layout.activity_main);

        buyingSpinner = findViewById(R.id.buyingSpinner);
        maintSpinner = findViewById(R.id.maintSpinner);
        doorsSpinner = findViewById(R.id.doorsSpinner);
        personsSpinner = findViewById(R.id.personsSpinner);
        lugBootSpinner = findViewById(R.id.lugBootSpinner);
        safetySpinner = findViewById(R.id.safetySpinner);

        setSpinnerSelectedColor(buyingSpinner);
        setSpinnerSelectedColor(maintSpinner);
        setSpinnerSelectedColor(doorsSpinner);
        setSpinnerSelectedColor(personsSpinner);
        setSpinnerSelectedColor(lugBootSpinner);
        setSpinnerSelectedColor(safetySpinner);

        predictButton = findViewById(R.id.predictButton);
        resultCard = findViewById(R.id.resultCard);
        resultText = findViewById(R.id.resultText);

        predictionsToggle = findViewById(R.id.predictionsToggle);
        modelPredictionsLayout = findViewById(R.id.modelPredictionsLayout);
        decisionTreeResult = findViewById(R.id.decisionTreeResult);
        randomForestResult = findViewById(R.id.randomForestResult);
        knnResult = findViewById(R.id.knnResult);

        predictionsToggle.setOnClickListener(v -> {

            if(modelPredictionsLayout.getVisibility() == View.GONE) {
                modelPredictionsLayout.setVisibility(View.VISIBLE);
                predictionsToggle.setText("Hide Model Predictions  ▲");
            }
            else{
                modelPredictionsLayout.setVisibility(View.GONE);
                predictionsToggle.setText("View Model Predictions  ▼");
            }

        });

        predictButton.setOnClickListener(v -> {

            decisionTreeResult.setText("-");
            randomForestResult.setText("-");
            knnResult.setText("-");

            try{
                JSONObject inputData = new JSONObject();

                inputData.put("buying", buyingSpinner.getSelectedItem().toString());
                inputData.put("maint", maintSpinner.getSelectedItem().toString());
                inputData.put("doors", doorsSpinner.getSelectedItem().toString());
                inputData.put("persons", personsSpinner.getSelectedItem().toString());
                inputData.put("lug_boot", lugBootSpinner.getSelectedItem().toString());
                inputData.put("safety", safetySpinner.getSelectedItem().toString());

                sendPredictionRequest(inputData.toString());

            } catch(Exception e){
                resultCard.setVisibility(View.VISIBLE);
                resultText.setText("Could not prepare vehicle data.");
            }

        });
    }

    private void sendPredictionRequest(String requestData){

        resultCard.setVisibility(View.VISIBLE);
        resultText.setText("Evaluating vehicle...");
        predictButton.setEnabled(false);

        new Thread(() -> {
            HttpURLConnection connection = null;

            try{
                long startTime = System.nanoTime();
                URL url = new URL(API_URL);

                connection = (HttpURLConnection) url.openConnection();

                connection.setRequestMethod("POST");
                connection.setRequestProperty("Content-Type", "application/json");

                connection.setConnectTimeout(10000);
                connection.setReadTimeout(10000);
                connection.setDoOutput(true);


                OutputStream outputStream = connection.getOutputStream();

                outputStream.write(requestData.getBytes(StandardCharsets.UTF_8));

                outputStream.close();

                int responseCode = connection.getResponseCode();

                InputStream inputStream;

                if(responseCode >= 200 && responseCode < 300){
                    inputStream = connection.getInputStream();
                }
                else{
                    inputStream = connection.getErrorStream();
                }

                BufferedReader reader = new BufferedReader(new InputStreamReader(inputStream, StandardCharsets.UTF_8));

                StringBuilder response = new StringBuilder();
                String line;

                while((line = reader.readLine()) != null){
                    response.append(line);
                }


                reader.close();

                long elapsedTime = (System.nanoTime() - startTime) / 1_000_000;

                Log.d("API_TIME", "Request-response time: " + elapsedTime + " ms");

                if(responseCode == 200){
                    JSONObject result = new JSONObject(response.toString());

                    String decisionTree = result.getString("decision_tree");
                    String randomForest = result.getString("random_forest");
                    String knn = result.getString("knn");

                    runOnUiThread(() -> {

                        resultText.setText(convertFormat(decisionTree));

                        decisionTreeResult.setText(convertFormat(decisionTree));
                        randomForestResult.setText(convertFormat(randomForest));
                        knnResult.setText(convertFormat(knn));

                        modelPredictionsLayout.setVisibility(View.GONE);
                        predictionsToggle.setText("View Model Predictions  ▼");

                        predictButton.setEnabled(true);
                    });
                }
                else{
                    JSONObject error = new JSONObject(response.toString());

                    String errorMessage = error.optString("error", "Server error");

                    runOnUiThread(() -> {
                        resultText.setText("Error: " + errorMessage);
                        predictButton.setEnabled(true);
                    });
                }

            } catch(Exception e){
                Log.e("API_ERROR", "Prediction request failed", e);

                String errorMessage;

                if(e instanceof SocketTimeoutException){
                    errorMessage = "Server response timed out. Please try again.";
                }
                else if(e instanceof ConnectException){
                    errorMessage = "Could not connect to server.";
                }
                else if(e instanceof UnknownHostException){
                    errorMessage = "Server address could not be found.";
                }
                else{
                    errorMessage = "An unexpected error occurred.";
                }

                runOnUiThread(() -> {
                    resultText.setText(errorMessage);
                    predictButton.setEnabled(true);
                });
            } finally {
                if(connection != null){
                    connection.disconnect();
                }
            }
        }).start();
    }

    private String convertFormat(String prediction){
        if(prediction.equals("unacc")){
            return "Unacceptable";
        }
        else if(prediction.equals("acc")){
            return "Acceptable";
        }
        else if(prediction.equals("good")){
            return "Good";
        }
        else if(prediction.equals("vgood")){
            return "Very Good";
        }
        else{
            return prediction;
        }
    }

    private void setSpinnerSelectedColor(Spinner spinner){
        spinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override
            public void onItemSelected(AdapterView<?> parent, View view, int position, long id) {
                ((TextView) view).setTextColor(getColor(R.color.text_dark));
            }

            @Override
            public void onNothingSelected(AdapterView<?> parent) {
            }
        });
    }
}