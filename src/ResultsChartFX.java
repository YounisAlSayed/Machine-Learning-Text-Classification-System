package AI;

import javafx.application.Application;
import javafx.scene.Scene;
import javafx.scene.chart.*;
import javafx.stage.Stage;

public class ResultsChartFX extends Application {

    // values injected before launch
    public static double[] lrMetrics;
    public static double[] dtMetrics;

    @Override
    public void start(Stage stage) {
        stage.setTitle("Model Comparison");

        CategoryAxis xAxis = new CategoryAxis();
        xAxis.setLabel("Metric");

        NumberAxis yAxis = new NumberAxis(0, 1, 0.1);
        yAxis.setLabel("Score");

        BarChart<String, Number> chart = new BarChart<>(xAxis, yAxis);
        chart.setTitle("Logistic Regression vs Decision Tree");

        XYChart.Series<String, Number> lrSeries = new XYChart.Series<>();
        lrSeries.setName("Logistic Regression");

        XYChart.Series<String, Number> dtSeries = new XYChart.Series<>();
        dtSeries.setName("Decision Tree");

        String[] metrics = {"Accuracy", "Precision", "Recall", "F1-score"};

        for (int i = 0; i < metrics.length; i++) {
            lrSeries.getData().add(new XYChart.Data<>(metrics[i], lrMetrics[i]));
            dtSeries.getData().add(new XYChart.Data<>(metrics[i], dtMetrics[i]));
        }

        chart.getData().addAll(lrSeries, dtSeries);

        Scene scene = new Scene(chart, 800, 500);
        stage.setScene(scene);
        stage.show();
    }
}
