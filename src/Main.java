package AI;
import java.util.*;

public class Main {

    public static void main(String[] args) throws Exception {

        String path = "ag_news.csv"; // <-- change to your dataset path

        HuggingFaceDownloader.downloadIfNotExists(path);
        // 1) Load
        List<NewsSample> data = DatasetLoader.loadCSV(path);

        // 2) Preprocess
        for (NewsSample s : data) {
            s.tokens = TextProcessor.preprocess(s.text);
        }

        // 3) Split
        TrainTestSplit.SplitResult split = TrainTestSplit.split(data, 0.8, 42);

        List<NewsSample> train = split.train;
        List<NewsSample> test = split.test;

        // 4) TF-IDF
        TFIDFVectorizer vec = new TFIDFVectorizer();
        vec.fit(train, 5000);

        double[][] Xtrain = vec.transformAll(train);
        double[][] Xtest = vec.transformAll(test);

        int[] yTrain = train.stream().mapToInt(s -> s.label).toArray();
        int[] yTest = test.stream().mapToInt(s -> s.label).toArray();

        // ==============================
        // Logistic Regression
        // ==============================
        LogisticRegressionOVR lr = new LogisticRegressionOVR(4, vec.vocabSize());
        lr.train(Xtrain, yTrain, 8, 0.05, 0.0001);

        int[] predLR = lr.predictAll(Xtest);

        // ==============================
        // Decision Tree
        // ==============================
        DecisionTreeID3 dt = new DecisionTreeID3(15);
        dt.train(Xtrain, yTrain);

        int[] predDT = dt.predictAll(Xtest);

        // ==============================
        // Evaluate LR
        // ==============================
        System.out.println("\n===============================");
        System.out.println("Logistic Regression Results");
        System.out.println("===============================");

        int[][] cmLR = EvaluationMetrics.confusionMatrix(yTest, predLR, 4);
        EvaluationMetrics.printConfusionMatrix(cmLR);

        double accLR = EvaluationMetrics.accuracy(yTest, predLR);
        double pLR = EvaluationMetrics.macroPrecision(cmLR);
        double rLR = EvaluationMetrics.macroRecall(cmLR);
        double f1LR = EvaluationMetrics.macroF1(pLR, rLR);

        System.out.printf("Accuracy:  %.4f%n", accLR);
        System.out.printf("Precision: %.4f%n", pLR);
        System.out.printf("Recall:    %.4f%n", rLR);
        System.out.printf("F1-score:  %.4f%n", f1LR);

        // ==============================
        // Evaluate DT
        // ==============================
        System.out.println("\n===============================");
        System.out.println("Decision Tree Results");
        System.out.println("===============================");

        int[][] cmDT = EvaluationMetrics.confusionMatrix(yTest, predDT, 4);
        EvaluationMetrics.printConfusionMatrix(cmDT);

        double accDT = EvaluationMetrics.accuracy(yTest, predDT);
        double pDT = EvaluationMetrics.macroPrecision(cmDT);
        double rDT = EvaluationMetrics.macroRecall(cmDT);
        double f1DT = EvaluationMetrics.macroF1(pDT, rDT);

        System.out.printf("Accuracy:  %.4f%n", accDT);
        System.out.printf("Precision: %.4f%n", pDT);
        System.out.printf("Recall:    %.4f%n", rDT);
        System.out.printf("F1-score:  %.4f%n", f1DT);

        // ==============================
        // Print the decision tree
        // ==============================
        System.out.println("\n===== Decision Tree Structure (Simplified) =====");
        dt.printTree();
        
        ResultsChartFX.lrMetrics = new double[]{accLR, pLR, rLR, f1LR};
        ResultsChartFX.dtMetrics = new double[]{accDT, pDT, rDT, f1DT};
    }
}
