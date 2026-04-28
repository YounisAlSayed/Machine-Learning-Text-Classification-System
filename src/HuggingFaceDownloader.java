package AI;

import java.io.*;
import java.net.URL;
import java.nio.file.*;

public class HuggingFaceDownloader {

    // official AG News CSV (train split)
    private static final String DATASET_URL =
        "https://huggingface.co/datasets/wangrongsheng/ag_news/resolve/main/train.csv";

    public static void downloadIfNotExists(String localPath) throws IOException {

        File file = new File(localPath);
        if (file.exists()) {
            System.out.println("Dataset already exists locally.");
            return;
        }

        System.out.println("Downloading dataset from Hugging Face...");

        URL url = new URL(DATASET_URL);
        try (InputStream in = url.openStream()) {
            Files.copy(in, file.toPath(), StandardCopyOption.REPLACE_EXISTING);
        }

        System.out.println("Download completed: " + localPath);
    }
}
