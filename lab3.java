import java.io.*;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.nio.file.Files;
import java.util.Locale;

/// this uses decision teres and adaboost to see if 15 word snippets are English or dutch
/// Daniel "Pablo: Popovich
/// December 7, 2026
public class lab3 {
    static final int MAX_DEPTH = 6;
    static final int NUM_STUMPS=50;
    public static void main(String[] args) {

        //decides whether to train or predict
        if (args[0].equals("train")){
            train(args[1], args[2], args[3], args[4]);
        } else if (args[0].equals("predict")) {
            predict(args[1], args[2], args[3]);
        } else {
            System.out.println("Please choose either train or predict");
        }


    }

    /// reads the features file
    /// @param featurePath name of the feature file
    /// @return list of the features
    public static ArrayList<String> loadFeatures(String featurePath){
        ArrayList<String> features = new ArrayList<>();
        //reads feature file
        Path featureFile = Path.of(featurePath);
        try(BufferedReader reader = Files.newBufferedReader(featureFile)) {
            String line;
            while ((line = reader.readLine()) != null) {
                features.add(line.toLowerCase());
            }
        } catch (IOException e) {
            e.printStackTrace();
            throw new RuntimeException(e);
        }
        return features;

    }

    /// this makes a T/F list for each feature. Use a method so that both train and predict have the sme ghing
    /// @param text: the 15 wrod snippet
    /// @param features: thelist of features
    /// @return a list of boolean values where T says a snippet has a feature, and F means it doesnt
    static ArrayList<Boolean> featureValues(String text, ArrayList<String> features){
        ArrayList<Boolean> values = new ArrayList<>();
        for(String f: features){
            values.add(text.toLowerCase().contains(f));
        }
        return values;
    }

    /// this trains the model
    /// @param examplePath: file of the stuff to train on
    /// @param featuresPath: features to split on
    /// @param hypothosisOut: file to write to
    /// @param learningType: decision tree or adaboost
    public static void train(String examplePath, String featuresPath, String hypothosisOut, String learningType){
        ArrayList<String> features = loadFeatures(featuresPath); //list of features

        //each string is each line in the train model and with a T/F in each column,
        // corresponding to the features and whether it contains the feature or not
        ArrayList<String> categories = new ArrayList<>();


        ArrayList<Snippet> snippets = new ArrayList<>();


        //this reads the train file and for each line gives a T/F value for each feature
        Path trainFile = Path.of(examplePath);
        try(BufferedReader reader = Files.newBufferedReader(trainFile)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String lang = line.substring(0,line.indexOf("|"));
                String s = lang;
                line=line.substring(line.indexOf("|")+1);
                line=line.toLowerCase();
                snippets.add(new Snippet(lang, featureValues(line, features), 0));
            }
        } catch (IOException e) {
            e.printStackTrace();
            throw new RuntimeException(e);
        }


        for(Snippet s: snippets){
            s.weight=1.0/snippets.size();
        }


        //decision tree
        if(learningType.equals("dt")) {

            Node root = treeBuilder(snippets, 0, MAX_DEPTH);

//        System.out.println("root tests: " + features.get(root.featureIndex));
//        System.out.println("true side:  " + root.trueChild.language);
//        System.out.println("false side: " + root.falseChild.language);


            //printTree(root, 0, features);

            //this writes the tree to a file
            try (ObjectOutputStream oos = new ObjectOutputStream(Files.newOutputStream(Path.of(hypothosisOut)))) {
                ArrayList<Node> trees = new ArrayList<>();
                ArrayList<Double> weights = new ArrayList<>();
                trees.add(root);
                weights.add(1.0);
                Model model = new Model(trees, weights);
                oos.writeObject(model);
            } catch (IOException e) {
                e.printStackTrace();
                throw new RuntimeException(e);
            }
        }

        //adaboost
        else {

            ArrayList<Node> trees = new ArrayList<>();
            ArrayList<Double> weights = new ArrayList<>();

            for (int i = 0; i < NUM_STUMPS; i++) {
                Node stump = treeBuilder(snippets, 0, 1);
                //this calculates the error
                ArrayList<Boolean> correct = new ArrayList<>();
                double error = 0;
                for (Snippet s : snippets) {
                    Node current = stump;
                    while (current.featureIndex != -1) {
                        if (s.features.get(current.featureIndex)) {
                            current = current.trueChild;
                        } else {
                            current = current.falseChild;
                        }
                    }
                    if (current.language.equals(s.language)) {
                        correct.add(true);
                    } else {
                        correct.add(false);
                        error += s.weight;
                    }

                }

                //this is for xor
                if (error == 0){
                    error=0.0000001;
                }
                if(error>0.5){
                    break;
                }


                double alpha = 0.5 * Math.log((1 - error) / error);
                //System.out.println("Round " + i + " error: " + error + " alpha: " + alpha);
                trees.add(stump);
                weights.add(alpha);

                //second walkthrough
                for (Snippet s : snippets) {
                    Node current = stump;
                    while (current.featureIndex != -1) {
                        if (s.features.get(current.featureIndex)) {
                            current = current.trueChild;
                        } else {
                            current = current.falseChild;
                        }
                    }
                    int y;
                    int h;
                    if(s.language.equals("en")){
                        y=1;
                    } else{
                        y=-1;
                    }
                    if(current.language.equals("en")){
                        h=1;
                    } else{
                        h=-1;
                    }


                    s.weight*=Math.exp(-alpha* y*h);
                }
                //normalization
                double sum=0;
                for(Snippet s : snippets) {
                    sum+=s.weight;
                }
                for(Snippet s : snippets) {
                    s.weight/=sum;
                }

            }

            //System.out.println("Total trees in ensemble: " + trees.size());

            Model model = new Model(trees, weights);
            try (ObjectOutputStream oos = new ObjectOutputStream(Files.newOutputStream(Path.of(hypothosisOut)))) {
                oos.writeObject(model);
            } catch (IOException e) {
                e.printStackTrace();
                throw new RuntimeException(e);
            }

        }//end of adaboost





    }//end of train

    /// uses the training model to predict whether a line is in English or Dutch
    /// @param examplePath: file with the examples
    /// @param featuresPath: features file
    /// @param hypothosisPath: where to write predictions
    static void predict(String examplePath, String featuresPath, String hypothosisPath){
        ArrayList<String> features = loadFeatures(featuresPath);
        Model model;

        //reads the tree so that it can use it to predict
        try(ObjectInputStream ois = new ObjectInputStream(Files.newInputStream(Path.of(hypothosisPath)))){
            model = (Model) ois.readObject();
        } catch(IOException | ClassNotFoundException e){
            throw new RuntimeException(e);
        }

        ArrayList<Snippet> snippets = new ArrayList<>();

        try(BufferedReader reader = Files.newBufferedReader(Path.of(examplePath))) {
            String line;
            while ((line = reader.readLine()) != null) {
                line=line.toLowerCase();
                //snippets.add(new Snippet(line, featureValues(line, features), 0));
                ArrayList<Boolean> featureVals = featureValues(line, features);

                double englishTotal=0;
                double dutchTotal=0;
                for(int i=0; i<model.trees.size(); i++){
                    Node currentNode = model.trees.get(i);
                    while(currentNode.featureIndex!=-1){
                        if(featureVals.get(currentNode.featureIndex)){
                            currentNode=currentNode.trueChild;
                        } else{
                            currentNode=currentNode.falseChild;
                        }
                    }
                    if(currentNode.language.equals("en")){
                        englishTotal+=model.weights.get(i);
                    } else{
                        dutchTotal+=model.weights.get(i);
                    }
                }
                if(englishTotal>dutchTotal){
                    System.out.println("en");
                } else{
                    System.out.println("nl");
                }

            }
        } catch (IOException e) {
            e.printStackTrace();
            throw new RuntimeException(e);
        }


    }//end of predict



    /// this function builds a tree
    /// @param snippets: a list of snippets
    /// @param depth: the current depth
    /// @return node: the node for this part of the tree
    public static Node treeBuilder(ArrayList<Snippet> snippets, int depth, int maxDepth){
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


        //leaf nodes
        if(snippets.size()==0){
            return new Node(label, -1, null, null);
        }
        if(totalEnglishWeight==0 || totalDutchWeight==0){
            return new Node(label, -1, null, null);
        }
        if(depth==maxDepth){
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
        Node trueChild = treeBuilder(trueList, depth+1, maxDepth);
        Node falseChild = treeBuilder(falseList, depth+1, maxDepth);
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
            System.out.println(indent +node.language);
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
class Snippet implements Serializable{
    private static final long serialVersionUID = 1L;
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
class Node implements Serializable {
    private static final long serialVersionUID = 1L;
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

//adaboost model
class Model implements Serializable{
    private static final long serialVersionUID = 1L;
    ArrayList<Node> trees;
    ArrayList<Double> weights;

    Model(ArrayList<Node> trees, ArrayList<Double> weights){
        this.trees = trees;
        this.weights = weights;
    }
}