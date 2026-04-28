package AI;
public class EvaluationMetrics {

    public static int[][] confusionMatrix(int[] yTrue, int[] yPred, int numClasses) {
        int[][] cm = new int[numClasses][numClasses];
        for (int i = 0; i < yTrue.length; i++) {
            cm[yTrue[i]][yPred[i]]++;
        }
        return cm;
    }

    public static double accuracy(int[] yTrue, int[] yPred) {
        int correct = 0;
        for (int i = 0; i < yTrue.length; i++) {
            if (yTrue[i] == yPred[i]) correct++;
        }
        return (double) correct / yTrue.length;
    }

    public static double macroPrecision(int[][] cm) {
        int k = cm.length;
        double sum = 0;

        for (int c = 0; c < k; c++) {
            int tp = cm[c][c];
            int fp = 0;
            for (int r = 0; r < k; r++) {
                if (r != c) fp += cm[r][c];
            }
            double p = (tp + fp == 0) ? 0 : (double) tp / (tp + fp);
            sum += p;
        }
        return sum / k;
    }

    public static double macroRecall(int[][] cm) {
        int k = cm.length;
        double sum = 0;

        for (int c = 0; c < k; c++) {
            int tp = cm[c][c];
            int fn = 0;
            for (int col = 0; col < k; col++) {
                if (col != c) fn += cm[c][col];
            }
            double r = (tp + fn == 0) ? 0 : (double) tp / (tp + fn);
            sum += r;
        }
        return sum / k;
    }

    public static double macroF1(double macroP, double macroR) {
        if (macroP + macroR == 0) return 0;
        return 2 * macroP * macroR / (macroP + macroR);
    }

    public static void printConfusionMatrix(int[][] cm) {
        System.out.println("\nConfusion Matrix (rows=true, cols=pred):");
        for (int i = 0; i < cm.length; i++) {
            for (int j = 0; j < cm.length; j++) {
                System.out.print(cm[i][j] + "\t");
            }
            System.out.println();
        }
    }
}
