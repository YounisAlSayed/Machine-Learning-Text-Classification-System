package AI;
import java.util.*;

public class DecisionTreeID3 {

    public static class Node {
        int featureIndex = -1; // split feature
        Node left;  // feature absent
        Node right; // feature present
        int label = -1; // if leaf
    }

    private Node root;
    private int maxDepth = 15;

    public DecisionTreeID3(int maxDepth) {
        this.maxDepth = maxDepth;
    }

    public void train(double[][] X, int[] y) {
        List<Integer> features = new ArrayList<>();
        for (int i = 0; i < X[0].length; i++) features.add(i);

        List<Integer> indices = new ArrayList<>();
        for (int i = 0; i < X.length; i++) indices.add(i);

        root = build(X, y, indices, features, 0);
    }

    private Node build(double[][] X, int[] y, List<Integer> indices, List<Integer> features, int depth) {
        Node node = new Node();

        int majority = majorityLabel(y, indices);
        if (allSameLabel(y, indices) || features.isEmpty() || depth >= maxDepth) {
            node.label = majority;
            return node;
        }

        int bestFeature = -1;
        double bestGain = -1;

        for (int f : features) {
            double gain = informationGain(X, y, indices, f);
            if (gain > bestGain) {
                bestGain = gain;
                bestFeature = f;
            }
        }

        if (bestFeature == -1 || bestGain <= 1e-9) {
            node.label = majority;
            return node;
        }

        node.featureIndex = bestFeature;

        List<Integer> leftIdx = new ArrayList<>();
        List<Integer> rightIdx = new ArrayList<>();

        for (int i : indices) {
            // treat TF-IDF as binary presence
            if (X[i][bestFeature] > 0) rightIdx.add(i);
            else leftIdx.add(i);
        }

        if (leftIdx.isEmpty() || rightIdx.isEmpty()) {
            node.label = majority;
            return node;
        }

        List<Integer> newFeatures = new ArrayList<>(features);
        newFeatures.remove((Integer) bestFeature);

        node.left = build(X, y, leftIdx, newFeatures, depth + 1);
        node.right = build(X, y, rightIdx, newFeatures, depth + 1);

        return node;
    }

    private boolean allSameLabel(int[] y, List<Integer> indices) {
        int first = y[indices.get(0)];
        for (int i : indices) if (y[i] != first) return false;
        return true;
    }

    private int majorityLabel(int[] y, List<Integer> indices) {
        Map<Integer, Integer> count = new HashMap<>();
        for (int i : indices) {
            count.put(y[i], count.getOrDefault(y[i], 0) + 1);
        }
        int best = -1, bestCount = -1;
        for (var e : count.entrySet()) {
            if (e.getValue() > bestCount) {
                bestCount = e.getValue();
                best = e.getKey();
            }
        }
        return best;
    }

    private double entropy(int[] y, List<Integer> indices) {
        Map<Integer, Integer> count = new HashMap<>();
        for (int i : indices) {
            count.put(y[i], count.getOrDefault(y[i], 0) + 1);
        }

        double ent = 0;
        double total = indices.size();

        for (int c : count.keySet()) {
            double p = count.get(c) / total;
            ent -= p * (Math.log(p) / Math.log(2));
        }
        return ent;
    }

    private double informationGain(double[][] X, int[] y, List<Integer> indices, int feature) {
        double parentEntropy = entropy(y, indices);

        List<Integer> left = new ArrayList<>();
        List<Integer> right = new ArrayList<>();

        for (int i : indices) {
            if (X[i][feature] > 0) right.add(i);
            else left.add(i);
        }

        if (left.isEmpty() || right.isEmpty()) return 0;

        double total = indices.size();
        double childEntropy = (left.size() / total) * entropy(y, left)
                            + (right.size() / total) * entropy(y, right);

        return parentEntropy - childEntropy;
    }

    public int predict(double[] x) {
        Node node = root;

        while (node.label == -1) {
            int f = node.featureIndex;
            if (x[f] > 0) node = node.right;
            else node = node.left;
        }

        return node.label;
    }

    public int[] predictAll(double[][] X) {
        int[] pred = new int[X.length];
        for (int i = 0; i < X.length; i++) pred[i] = predict(X[i]);
        return pred;
    }

    public void printTree() {
        printNode(root, 0);
    }

    private void printNode(Node node, int depth) {
        String indent = "  ".repeat(depth);

        if (node.label != -1) {
            System.out.println(indent + "Leaf -> class " + node.label);
            return;
        }

        System.out.println(indent + "if feature[" + node.featureIndex + "] > 0:");
        printNode(node.right, depth + 1);
        System.out.println(indent + "else:");
        printNode(node.left, depth + 1);
    }
}
