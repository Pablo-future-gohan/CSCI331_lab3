import java.io.BufferedReader;
import java.io.FileReader;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.nio.file.Files;
import java.io.IOException;
import java.util.Locale;

/// Danie  "Pablo" Popovich
/// this program takes hundreds of random 15 word snippets from various wiki
/// pages in English and Dutch to train a decision tree model
/// December 7, 2026
public class lab3 {

    public static void main(String[] args) {

        ArrayList<String> features = new ArrayList<>(); //list of features

        //each string is each line in the train model and with a T/F in each column,
        // corresponding to the features and whether it contains the feature or not
        ArrayList<String> categories = new ArrayList<>();


        //reads feature file
        Path featureFile = Path.of(args[1]);
        try(BufferedReader reader = Files.newBufferedReader(featureFile)) {
            String line;
            while ((line = reader.readLine()) != null) {
                features.add(line.toLowerCase());
            }
        } catch (IOException e) {
            e.printStackTrace();
            throw new RuntimeException(e);
        }


        //this reads the train file and for each line gives a T/F value for each feature
        Path trainFile = Path.of(args[0]);
        try(BufferedReader reader = Files.newBufferedReader(trainFile)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String lang = line.substring(0,line.indexOf("|"));
                String s = lang;
                line=line.substring(3);
                line=line.toLowerCase();
                for(String f: features){
                    if(line.contains(f)){
                        s+=" T";
                    } else{
                        s+=" F";
                    }
                }
                categories.add(s);
            }
        } catch (IOException e) {
            e.printStackTrace();
            throw new RuntimeException(e);
        }


        //converts every categoryh string into a snippet objext
        ArrayList<Snippet> snippets = new ArrayList<>();
        for(String c: categories){
            ArrayList<Boolean> feats = new ArrayList<>();
            String[] cs = c.split(" ");
            String lang= cs[0];
            for(int i=1; i<cs.length;i++){
                if(cs[i].equals("T")){
                    feats.add(true);
                } else{
                    feats.add(false);
                }
            }
            snippets.add(new Snippet(lang, feats, (double) 1/ (double) categories.size()));
        }

        System.out.println(snippets.size());


    }
}

//this turns every snippet of 15 words into an object where each it contains
//the language of the snippet and a boolean list of the features, saying if it's true or false
class Snippet{
    String language;
    ArrayList<Boolean> features;
    double weight;

    Snippet(String language, ArrayList<Boolean> features,  double weight){
        this.language = language;
        this.features = features;
        this.weight = weight;
    }

}