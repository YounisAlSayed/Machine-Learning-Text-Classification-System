package AI;
import java.util.*;

public class TrainTestSplit {

    public static class SplitResult {
        public List<NewsSample> train;
        public List<NewsSample> test;

        public SplitResult(List<NewsSample> train, List<NewsSample> test) {
            this.train = train;
            this.test = test;
        }
    }

    public static SplitResult split(List<NewsSample> data, double trainRatio, long seed) {
        List<NewsSample> copy = new ArrayList<>(data);
        Collections.shuffle(copy, new Random(seed));

        int trainSize = (int) Math.round(copy.size() * trainRatio);

        List<NewsSample> train = new ArrayList<>(copy.subList(0, trainSize));
        List<NewsSample> test = new ArrayList<>(copy.subList(trainSize, copy.size()));

        return new SplitResult(train, test);
    }
}