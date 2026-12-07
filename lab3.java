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

    static final int MAX_DEPTH = 3;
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

        //this calculates entropy
        double entropy=0;
        double totalEnglishWeight=0;
        int totalNumEnglish=0;
        double totalDutchWeight=0;
        int totalNumDutch=0;
        for(Snippet s: snippets){
            if(s.language.equals("en")){
                totalEnglishWeight += s.weight;
                totalNumEnglish++;
            }
            else{
                totalDutchWeight += s.weight;
                totalNumDutch++;
            }
        }

        //this here is to make sure there isn't any division by 0 going on
        if(totalEnglishWeight+totalDutchWeight>0){
            double proportionEnglish=totalEnglishWeight/(totalEnglishWeight+totalDutchWeight);
            double proportionDutch=totalDutchWeight/(totalEnglishWeight+totalDutchWeight);

            if(proportionEnglish>0){
                entropy-=proportionEnglish * (Math.log(proportionEnglish) / Math.log(2));
            }
            if(proportionDutch>0){
                entropy-=proportionDutch * Math.log(proportionDutch) / Math.log(2);
            }
        }
        //System.out.println(entropy);
        //System.out.println(snippets.size());
        //System.out.println(snippets.toString());


        //calculates gain for each feature
        ArrayList<Double> gain= new ArrayList<>();
        for(int i=0; i<features.size(); i++){
            double trueEnglish = 0;
            double trueDutch = 0;
            double falseEnglish = 0;
            double falseDutch = 0;
            ArrayList<Boolean> trues = new  ArrayList<>();
            ArrayList<Boolean> falses = new  ArrayList<>();

            for(Snippet s: snippets){
                boolean hasFeature =s.features.get(i);
                if(s.language.equals("en")){
                    if(hasFeature){
                        trueEnglish+=s.weight;
                    } else{
                        falseEnglish+=s.weight;
                    }
                } else{
                    if(hasFeature){
                        trueDutch+=s.weight;
                    } else{
                        falseDutch+=s.weight;
                    }
                }
            }
            double trueTotal = trueEnglish+trueDutch;
            double falseTotal = falseEnglish+falseDutch;

            //calculates the entopy for the true values
            double trueEntropy = 0;
            if(trueTotal>0){
                double proportionEnglish = trueEnglish/trueTotal;
                if(proportionEnglish>0){
                    trueEntropy-=proportionEnglish * (Math.log(proportionEnglish)/Math.log(2));
                }
                double proportionDutch = trueDutch/trueTotal;
                if(proportionDutch>0){
                    trueEntropy-=proportionDutch * (Math.log(proportionDutch)/Math.log(2));
                }
            }

            //calculates tntropy for the false values
            double falseEntropy = 0;
            if(falseTotal>0){
                double proportionEnglish = falseEnglish/falseTotal;
                if(proportionEnglish>0){
                    falseEntropy-=proportionEnglish * (Math.log(proportionEnglish)/Math.log(2));
                }
                double proportionDutch = falseDutch/falseTotal;
                if(proportionDutch>0){
                    falseEntropy-=proportionDutch * (Math.log(proportionDutch)/Math.log(2));
                }
            }

            double g = entropy - (trueTotal / (trueTotal+falseTotal)) * trueEntropy - (falseTotal / (trueTotal+falseTotal)) * falseEntropy;
            gain.add(g);

        }
        int bestIndex = 0;
        for (int i = 0; i < features.size(); i++) {
            if(gain.get(i)>gain.get(bestIndex)){
                bestIndex = i;
            }
//            System.out.println(features.get(i) + ": " + gain.get(i));
        }
        //System.out.println(features.get(bestIndex) +": "+ gain.get(bestIndex));


        Node root = treeBuilder(snippets, 0);
//        System.out.println("root tests: " + features.get(root.featureIndex));
//        System.out.println("true side:  " + root.trueChild.language);
//        System.out.println("false side: " + root.falseChild.language);


        printTree(root, 0, features);


    }//end of main

    /// this function builds a tree
    /// @param snippets: a list of snippets
    /// @param depth: the current depth
    /// @return node: the node for this part of the tree
    public static Node treeBuilder(ArrayList<Snippet> snippets, int depth){
        double totalEnglishWeight = 0;
        double totalDutchWeight = 0;
        for(Snippet s: snippets){
            if(s.language.equals("en")){
                totalEnglishWeight += s.weight;
            }
            else{
                totalDutchWeight += s.weight;
            }
        }
        String label = "";
        if(totalEnglishWeight>= totalDutchWeight){
            label="en";
        } else{
            label="nl";
        }


        if(snippets.size()==0){
            return new Node(label, -1, null, null);
        }
        if(totalEnglishWeight==0 || totalDutchWeight==0){
            return new Node(label, -1, null, null);
        }
        if(depth==MAX_DEPTH){
            return new Node(label, -1, null, null);
        }



        //entropy of the group
        double entropy=0;
        if(totalEnglishWeight+totalDutchWeight>0) {
            double proportionEnglish = totalEnglishWeight / (totalEnglishWeight + totalDutchWeight);
            double proportionDutch = totalDutchWeight / (totalEnglishWeight + totalDutchWeight);

            if (proportionEnglish > 0) {
                entropy -= proportionEnglish * (Math.log(proportionEnglish) / Math.log(2));
            }
            if (proportionDutch > 0) {
                entropy -= proportionDutch * Math.log(proportionDutch) / Math.log(2);
            }
        }



            //gain of each feature
            ArrayList<Double> gain= new ArrayList<>();
            for(int i=0; i<snippets.get(0).features.size(); i++){
                double trueEnglish = 0;
                double trueDutch = 0;
                double falseEnglish = 0;
                double falseDutch = 0;
                ArrayList<Boolean> trues = new  ArrayList<>();
                ArrayList<Boolean> falses = new  ArrayList<>();

                for(Snippet s: snippets){
                    boolean hasFeature =s.features.get(i);
                    if(s.language.equals("en")){
                        if(hasFeature){
                            trueEnglish+=s.weight;
                        } else{
                            falseEnglish+=s.weight;
                        }
                    } else{
                        if(hasFeature){
                            trueDutch+=s.weight;
                        } else{
                            falseDutch+=s.weight;
                        }
                    }
                }
                double trueTotal = trueEnglish+trueDutch;
                double falseTotal = falseEnglish+falseDutch;

                //calculates the entopy for the true values
                double trueEntropy = 0;
                if(trueTotal>0){
                    double proportionEnglish = trueEnglish/trueTotal;
                    if(proportionEnglish>0){
                        trueEntropy-=proportionEnglish * (Math.log(proportionEnglish)/Math.log(2));
                    }
                    double proportionDutch = trueDutch/trueTotal;
                    if(proportionDutch>0){
                        trueEntropy-=proportionDutch * (Math.log(proportionDutch)/Math.log(2));
                    }
                }

                //calculates tntropy for the false values
                double falseEntropy = 0;
                if(falseTotal>0){
                    double proportionEnglish = falseEnglish/falseTotal;
                    if(proportionEnglish>0){
                        falseEntropy-=proportionEnglish * (Math.log(proportionEnglish)/Math.log(2));
                    }
                    double proportionDutch = falseDutch/falseTotal;
                    if(proportionDutch>0){
                        falseEntropy-=proportionDutch * (Math.log(proportionDutch)/Math.log(2));
                    }
                }

                double g = entropy - (trueTotal / (trueTotal+falseTotal)) * trueEntropy - (falseTotal / (trueTotal+falseTotal)) * falseEntropy;
                gain.add(g);
            }

            int bestIndex = 0;
            for (int i = 0; i < gain.size(); i++) {
                if(gain.get(i)>gain.get(bestIndex)){
                    bestIndex = i;
                }
            }
        ArrayList<Snippet> trueList = new ArrayList<>();
        ArrayList<Snippet> falseList = new ArrayList<>();
        for(Snippet s: snippets){
            if(s.features.get(bestIndex)){
                trueList.add(s);
            } else{
                falseList.add(s);
            }
        }
        if(trueList.size()==0 || falseList.size()==0){
            return new Node (label, -1, null, null);
        }

        //makes a true/false child and continues building the tree downwards
        Node trueChild = treeBuilder(trueList, depth+1);
        Node falseChild = treeBuilder(falseList, depth+1);
        return new Node(null, bestIndex, falseChild, trueChild);

        }//end of treeBuilder


    /// this prints the three
    /// @param node: a node
    /// @param depth: the current depth
    /// @param features: the features
    ///
    static void printTree(Node node, int depth, ArrayList<String> features) {
        String indent="";
        for(int i=0; i<depth; i++){
            indent+="   ";
        }
        if(node.featureIndex==-1){
            System.out.println(indent+node.language);
        } else{
            System.out.println(indent+features.get(node.featureIndex)+"?");
            System.out.println(indent+" true:");
            printTree(node.trueChild, depth+1, features);
            System.out.println(indent+" false:");
            printTree(node.falseChild, depth+1, features);
        }
    }

}//end of lab3 class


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
//goood

//makes a node object for the tree
class Node{
    String language;
    int featureIndex;
    Node falseChild;
    Node trueChild;


    Node(String language, int featureIndex, Node falseChild, Node trueChild){
        this.language = language;
        this.featureIndex = featureIndex;
        this.falseChild = falseChild;
        this.trueChild = trueChild;
    }
}