package AI;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.parquet.avro.AvroParquetReader;
import org.apache.parquet.hadoop.ParquetReader;
import org.apache.avro.generic.GenericRecord;

import java.util.ArrayList;
import java.util.List;

public class DatasetLoader {

    public static List<NewsSample> read(String filePath) throws Exception {
        List<NewsSample> data = new ArrayList<>();

        Path path = new Path(filePath);
        Configuration conf = new Configuration();

        ParquetReader<GenericRecord> reader =
                AvroParquetReader.<GenericRecord>builder(path)
                        .withConf(conf)
                        .build();

        GenericRecord record;
        while ((record = reader.read()) != null) {
            String text = record.get("text").toString();
            int label = Integer.parseInt(record.get("label").toString());

            data.add(new NewsSample(text, label));
        }

        reader.close();
        return data;
    }
}
