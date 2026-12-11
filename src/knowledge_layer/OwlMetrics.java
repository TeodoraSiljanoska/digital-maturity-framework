import java.io.File;
import java.util.LinkedHashMap;
import java.util.Map;

import org.semanticweb.owlapi.apibinding.OWLManager;
import org.semanticweb.owlapi.model.AxiomType;
import org.semanticweb.owlapi.model.OWLOntology;
import org.semanticweb.owlapi.model.OWLOntologyManager;

/**
 * Ontology metrics of an OWL file, counted with the OWL API (the library behind
 * the "Ontology metrics" view of Protege). Prints one JSON object.
 *
 * Run through knowledge_layer.validate.owl_metrics, or directly with a JDK 11+:
 *
 *     java -cp path/to/HermiT.jar OwlMetrics.java path/to/ontology.owl
 */
public class OwlMetrics {
    public static void main(String[] args) throws Exception {
        OWLOntologyManager manager = OWLManager.createOWLOntologyManager();
        OWLOntology o = manager.loadOntologyFromOntologyDocument(new File(args[0]));
        Map<String, Integer> r = new LinkedHashMap<String, Integer>();
        r.put("axioms", o.getAxiomCount());
        r.put("logical_axioms", o.getLogicalAxiomCount());
        r.put("declarations", o.getAxiomCount(AxiomType.DECLARATION));
        r.put("classes", o.getClassesInSignature().size());
        r.put("object_properties", o.getObjectPropertiesInSignature().size());
        r.put("data_properties", o.getDataPropertiesInSignature().size());
        r.put("individuals", o.getIndividualsInSignature().size());
        r.put("annotation_properties", o.getAnnotationPropertiesInSignature().size());
        r.put("subclass_of", o.getAxiomCount(AxiomType.SUBCLASS_OF));
        r.put("equivalent_classes", o.getAxiomCount(AxiomType.EQUIVALENT_CLASSES));
        r.put("disjoint_classes", o.getAxiomCount(AxiomType.DISJOINT_CLASSES));
        r.put("functional_object_properties", o.getAxiomCount(AxiomType.FUNCTIONAL_OBJECT_PROPERTY));
        r.put("functional_data_properties", o.getAxiomCount(AxiomType.FUNCTIONAL_DATA_PROPERTY));
        r.put("sub_property_chains", o.getAxiomCount(AxiomType.SUB_PROPERTY_CHAIN_OF));
        r.put("class_assertions", o.getAxiomCount(AxiomType.CLASS_ASSERTION));
        r.put("object_property_assertions", o.getAxiomCount(AxiomType.OBJECT_PROPERTY_ASSERTION));
        r.put("data_property_assertions", o.getAxiomCount(AxiomType.DATA_PROPERTY_ASSERTION));
        r.put("annotation_assertions", o.getAxiomCount(AxiomType.ANNOTATION_ASSERTION));
        StringBuilder sb = new StringBuilder("{");
        for (Map.Entry<String, Integer> e : r.entrySet()) {
            if (sb.length() > 1) {
                sb.append(", ");
            }
            sb.append('"').append(e.getKey()).append("\": ").append(e.getValue());
        }
        System.out.println(sb.append('}'));
    }
}
