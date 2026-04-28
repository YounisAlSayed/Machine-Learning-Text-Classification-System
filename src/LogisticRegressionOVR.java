package AI;
import java.util.Random;

public class LogisticRegressionOVR {

    private int numClasses;
    private int numFeatures;
    private double[][] W; // W[class][feature]
    private double[] B;   // bias per class

    public LogisticRegressionOVR(int numClasses, int numFeatures) {
        this.numClasses = numClasses;
        this.numFeatures = numFeatures;
        this.W = new double[numClasses][numFeatures];
        this.B = new double[numClasses];

        // small random init
        Random r = new Random(42);
        for (int c = 0; c < numClasses; c++) {
            for (int f = 0; f < numFeatures; f++) {
                W[c][f] = (r.nextDouble() - 0.5) * 0.01;
            }
            B[c] = 0;
        }
    }

    private double sigmoid(double z) {
        if (z < -30) return 1e-13;
        if (z > 30) return 1.0 - 1e-13;
        return 1.0 / (1.0 + Math.exp(-z));
    }

    private double dot(double[] w, double[] x) {
        double sum = 0;
        for (int i = 0; i < x.length; i++) sum += w[i] * x[i];
        return sum;
    }

    public void train(double[][] X, int[] y, int epochs, double lr, double lambda) {
        int n = X.length;

        for (int epoch = 0; epoch < epochs; epoch++) {
            for (int i = 0; i < n; i++) {
                double[] xi = X[i];

                for (int c = 0; c < numClasses; c++) {
                    int yi = (y[i] == c) ? 1 : 0;

                    double z = dot(W[c], xi) + B[c];
                    double pred = sigmoid(z);
                    double error = yi - pred;

                    // update weights
                    for (int f = 0; f < numFeatures; f++) {
                        // L2 regularization
                        W[c][f] += lr * (error * xi[f] - lambda * W[c][f]);
                    }

                    // update bias
                    B[c] += lr * error;
                }
            }
        }
    }

    public int predict(double[] x) {
        int bestClass = 0;
        double bestScore = -1;

        for (int c = 0; c < numClasses; c++) {
            double score = sigmoid(dot(W[c], x) + B[c]);
            if (score > bestScore) {
                bestScore = score;
                bestClass = c;
            }
        }

        return bestClass;
    }

    public int[] predictAll(double[][] X) {
        int[] pred = new int[X.length];
        for (int i = 0; i < X.length; i++) pred[i] = predict(X[i]);
        return pred;
    }
}
