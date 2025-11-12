# -*- coding: utf-8 -*-

from google.colab import drive
drive.mount('/content/drive')

"""## Activity"""

import pandas as pd
activity_features1=pd.read_csv('PATH/dataset/INS-W_1/FeatureData/steps.csv')
activity_features2=pd.read_csv('PATH/dataset/INS-W_2/FeatureData/steps.csv')
activity_features3=pd.read_csv('PATH/dataset/INS-W_3/FeatureData/steps.csv')
activity_features4=pd.read_csv('PATH/dataset/INS-W_4/FeatureData/steps.csv')
activity_features1=activity_features1[['pid', 'date','f_steps:fitbit_steps_intraday_rapids_avgsteps:allday',
                                      'f_steps:fitbit_steps_intraday_rapids_sumdurationactivebout:allday',
                                       'f_steps:fitbit_steps_intraday_rapids_avgdurationactivebout:allday']]
activity_features2=activity_features2[['pid', 'date','f_steps:fitbit_steps_intraday_rapids_avgsteps:allday',
                                      'f_steps:fitbit_steps_intraday_rapids_sumdurationactivebout:allday',
                                       'f_steps:fitbit_steps_intraday_rapids_avgdurationactivebout:allday']]
activity_features3=activity_features3[['pid', 'date','f_steps:fitbit_steps_intraday_rapids_avgsteps:allday',
                                      'f_steps:fitbit_steps_intraday_rapids_sumdurationactivebout:allday',
                                       'f_steps:fitbit_steps_intraday_rapids_avgdurationactivebout:allday']]
activity_features4=activity_features4[['pid', 'date','f_steps:fitbit_steps_intraday_rapids_avgsteps:allday',
                                      'f_steps:fitbit_steps_intraday_rapids_sumdurationactivebout:allday',
                                       'f_steps:fitbit_steps_intraday_rapids_avgdurationactivebout:allday']]

training_activity=pd.concat([activity_features1,activity_features2])
validation_activity=pd.concat([activity_features3,activity_features4])

activity_features={
    'f_steps:fitbit_steps_intraday_rapids_avgsteps:allday':'avg_steps',
                   'f_steps:fitbit_steps_intraday_rapids_sumdurationactivebout:allday':'sum_activebout',
                   'f_steps:fitbit_steps_intraday_rapids_avgdurationactivebout:allday':'avg_activebout'
                   }


training_activity=training_activity.rename(columns=activity_features)
validation_activity=validation_activity.rename(columns=activity_features)

"""## Sedentary activity"""

sed1=pd.read_csv('PATH/dataset/INS-W_1/FeatureData/steps.csv')
sed2=pd.read_csv('PATH/dataset/INS-W_2/FeatureData/steps.csv')
sed3=pd.read_csv('PATH/dataset/INS-W_3/FeatureData/steps.csv')
sed4=pd.read_csv('PATH/dataset/INS-W_4/FeatureData/steps.csv')
sed1=sed1[['pid', 'date','f_steps:fitbit_steps_intraday_rapids_countepisodesedentarybout:allday',
           'f_steps:fitbit_steps_intraday_rapids_avgdurationsedentarybout:allday',
                                      'f_steps:fitbit_steps_intraday_rapids_sumdurationsedentarybout:allday']]
sed2=sed2[['pid', 'date','f_steps:fitbit_steps_intraday_rapids_countepisodesedentarybout:allday',
           'f_steps:fitbit_steps_intraday_rapids_avgdurationsedentarybout:allday',
                                      'f_steps:fitbit_steps_intraday_rapids_sumdurationsedentarybout:allday']]
sed3=sed3[['pid', 'date','f_steps:fitbit_steps_intraday_rapids_countepisodesedentarybout:allday',
           'f_steps:fitbit_steps_intraday_rapids_avgdurationsedentarybout:allday',
                                      'f_steps:fitbit_steps_intraday_rapids_sumdurationsedentarybout:allday']]
sed4=sed4[['pid', 'date','f_steps:fitbit_steps_intraday_rapids_countepisodesedentarybout:allday',
           'f_steps:fitbit_steps_intraday_rapids_avgdurationsedentarybout:allday',
                                      'f_steps:fitbit_steps_intraday_rapids_sumdurationsedentarybout:allday']]

training_sed=pd.concat([sed1,sed2])
validation_sed=pd.concat([sed3,sed4])

sed_features={
    'f_steps:fitbit_steps_intraday_rapids_countepisodesedentarybout:allday':'Number of sedentary bouts',
                   'f_steps:fitbit_steps_intraday_rapids_avgdurationsedentarybout:allday':'Average sedentary bout duration',
                   'f_steps:fitbit_steps_intraday_rapids_sumdurationsedentarybout:allday':'Total sedentary bout duration'
}
training_sed=training_sed.rename(columns=sed_features)
validation_sed=validation_sed.rename(columns=sed_features)

"""## phone usage"""

phone_usage1=pd.read_csv('PATH/dataset/INS-W_1/FeatureData/screen.csv')
phone_usage1=phone_usage1[['pid','date','f_screen:phone_screen_rapids_avgdurationunlock:allday',
                           'f_screen:phone_screen_rapids_maxdurationunlock:allday',
                           'f_screen:phone_screen_rapids_countepisodeunlock:allday'
                           ]]
phone_usage2=pd.read_csv('PATH/dataset/INS-W_2/FeatureData/screen.csv')
phone_usage2=phone_usage2[['pid','date','f_screen:phone_screen_rapids_avgdurationunlock:allday',
                           'f_screen:phone_screen_rapids_maxdurationunlock:allday',
                            'f_screen:phone_screen_rapids_countepisodeunlock:allday'
                           ]]
phone_usage3=pd.read_csv('PATH/dataset/INS-W_3/FeatureData/screen.csv')
phone_usage3=phone_usage3[['pid','date','f_screen:phone_screen_rapids_avgdurationunlock:allday',
                           'f_screen:phone_screen_rapids_maxdurationunlock:allday',
                              'f_screen:phone_screen_rapids_countepisodeunlock:allday'
                           ]]
phone_usage4=pd.read_csv('PATH/dataset/INS-W_4/FeatureData/screen.csv')
phone_usage4=phone_usage4[['pid','date','f_screen:phone_screen_rapids_avgdurationunlock:allday',
                           'f_screen:phone_screen_rapids_maxdurationunlock:allday',
                              'f_screen:phone_screen_rapids_countepisodeunlock:allday']]

training_phone=pd.concat([phone_usage1,phone_usage2])
validation_phone=pd.concat([phone_usage3,phone_usage4])

phone_features={
    'f_screen:phone_screen_rapids_avgdurationunlock:allday':'Average duration of all unlock episodes',
    'f_screen:phone_screen_rapids_maxdurationunlock:allday':'Maximum duration of all unlock episodes',
    'f_screen:phone_screen_rapids_countepisodeunlock:allday':'Number of unlock episodes'
}
training_phone=training_phone.rename(columns=phone_features)
validation_phone=validation_phone.rename(columns=phone_features)

"""## location details"""

loc1=pd.read_csv('PATH/dataset/INS-W_1/FeatureData/location.csv')
loc2=pd.read_csv('PATH/dataset/INS-W_2/FeatureData/location.csv')
loc3=pd.read_csv('PATH/dataset/INS-W_3/FeatureData/location.csv')
loc4=pd.read_csv('PATH/dataset/INS-W_4/FeatureData/location.csv')
loc1=loc1[['pid','date','f_loc:phone_locations_barnett_circdnrtn:allday', 'f_loc:phone_locations_barnett_hometime:allday',
            'f_loc:phone_locations_barnett_maxhomedist:allday',  'f_loc:phone_locations_doryab_avgspeed:allday']]
loc2=loc2[['pid','date','f_loc:phone_locations_barnett_circdnrtn:allday', 'f_loc:phone_locations_barnett_hometime:allday',
            'f_loc:phone_locations_barnett_maxhomedist:allday',  'f_loc:phone_locations_doryab_avgspeed:allday']]
loc3=loc3[['pid','date','f_loc:phone_locations_barnett_circdnrtn:allday', 'f_loc:phone_locations_barnett_hometime:allday',
            'f_loc:phone_locations_barnett_maxhomedist:allday',  'f_loc:phone_locations_doryab_avgspeed:allday']]
loc4=loc4[['pid','date','f_loc:phone_locations_barnett_circdnrtn:allday', 'f_loc:phone_locations_barnett_hometime:allday',
            'f_loc:phone_locations_barnett_maxhomedist:allday']]

# pd.set_option('display.max_columns', None)  # Display all columns in the output
# print(loc1.columns.tolist())
training_loc=pd.concat([loc1,loc2])
validation_loc=pd.concat([loc3,loc4])

phone_features={
    'f_loc:phone_locations_barnett_circdnrtn:allday':'circadian routine',
    'f_loc:phone_locations_barnett_hometime:allday': 'Time at home',
    'f_loc:phone_locations_barnett_maxhomedist:allday': 'Maximum distance from home',
}
training_loc=training_loc.rename(columns=phone_features)
validation_loc=validation_loc.rename(columns=phone_features)

"""## Survey"""

survey1=pd.read_csv('PATH/dataset/INS-W_1/SurveyData/pre.csv')
survey2=pd.read_csv('PATH/dataset/INS-W_2/SurveyData/pre.csv')
survey3=pd.read_csv('PATH/dataset/INS-W_3/SurveyData/pre.csv')
survey4=pd.read_csv('PATH/dataset/INS-W_4/SurveyData/pre.csv')

survey1=survey1[['pid', 'date', 'UCLA_10items_PRE', 'SocialFit_PRE',
       '2waySSS_receiving_emotional_PRE', '2waySSS_giving_emotional_PRE',
       '2waySSS_giving_instrumental_PRE', '2waySSS_receiving_instrumental_PRE',
       'ERQ_reappraisal_PRE', 'ERQ_suppression_PRE', 'BRS_PRE', 'CHIPS_PRE',
       'PSS_10items_PRE', 'STAIS_PRE', 'MAAS_7items_PRE', 'CESD_9items_PRE',
       'CESD_10items_PRE', 'BFI10_extroversion_PRE', 'BFI10_agreeableness_PRE',
       'BFI10_conscientiousness_PRE', 'BFI10_neuroticism_PRE',
       'BFI10_openness_PRE']]
survey2=survey2[['pid', 'date', 'UCLA_10items_PRE', 'SocialFit_PRE',
       '2waySSS_receiving_emotional_PRE', '2waySSS_giving_emotional_PRE',
       '2waySSS_giving_instrumental_PRE', '2waySSS_receiving_instrumental_PRE',
       'ERQ_reappraisal_PRE', 'ERQ_suppression_PRE', 'BRS_PRE', 'CHIPS_PRE',
       'PSS_10items_PRE', 'PSS_14items_PRE', 'STAI_PRE', 'MAAS_15items_PRE',
       'CESD_9items_PRE', 'BDI2_PRE', 'BriefCope_adaptive_PRE',
       'BriefCope_maladaptive_PRE', 'GQ_PRE', 'FSPWB_PRE', 'EDS_PRE',
       'CEDH_PRE', 'BYAACQ_PRE', 'BFI10_extroversion_PRE',
       'BFI10_agreeableness_PRE', 'BFI10_conscientiousness_PRE',
       'BFI10_neuroticism_PRE', 'BFI10_openness_PRE']]

training_surey=pd.concat([survey1,survey2])

ema1=pd.read_csv('PATH/dataset/INS-W_1/SurveyData/ema.csv')
ema2=pd.read_csv('PATH/dataset/INS-W_2/SurveyData/ema.csv')
ema1=ema1[['pid', 'date', 'negative_affect_EMA']]
ema2=ema2[['pid', 'date', 'phq4_EMA', 'phq4_anxiety_EMA',
       'phq4_depression_EMA', 'pss4_EMA', 'positive_affect_EMA',
       'negative_affect_EMA']]

training_ema=pd.concat([ema1,ema2])

"""## All features"""

training_all=pd.merge(training_activity,training_sed,on=['pid','date'])

training_all1=pd.merge(training_all,training_phone,on=['pid','date'],how='left')

training_all2=pd.merge(training_all1,training_loc,on=['pid','date'],how='left')

training_all3=pd.merge(training_all2,training_surey,on=['pid','date'],how='left')

training_all4=pd.merge(training_all3,training_ema,on=['pid','date'],how='left')
valid_days_count = training_all4.notnull() \
                    .groupby(training_all4['pid']).sum()
keep_pids = valid_days_count[valid_days_count >= 30].index
training_all4 = training_all4[training_all4['pid'].isin(keep_pids)]
training_all4=training_all4.drop_duplicates(subset=['pid','date'])
training_all4

cluster_df=pd.read_csv('PATH/dataset/cluster_assignment.csv')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
features = ['mean_total_sleep',
       'mean_efficiency', 'mean_sleep_latency',
        'mean_bedtime', 'mean_waketime',
       'bedtime_variability', 'waketime_variability']
stats = cluster_df.groupby('cluster')[features].mean()
normalized = (stats - stats.min()) / (stats.max() - stats.min())
N = len(features)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, polar=True)
colors = {'0': 'purple', '1': 'yellow'}
for cluster in normalized.index:
    values = normalized.loc[cluster].values.tolist()
    values += values[:1]
    ax.plot(angles, values, color=colors[str(cluster)],
            linewidth=2, linestyle='solid',
            label=f'Cluster {cluster}')
    ax.fill(angles, values, color=colors[str(cluster)], alpha=0.25)
plt.xticks(angles[:-1], features, color='grey', size=10)
ax.set_rlabel_position(30)
plt.yticks([0.2, 0.4, 0.6, 0.8], ["20%","40%","60%","80%"], color="grey", size=8)
plt.ylim(0,1)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
plt.title('Cluster Behavior Profile', size=14, y=1.1)
plt.show()

training_all4 = training_all4[training_all4['pid'].isin(cluster_df['pid'])]
training_all4 = pd.merge(training_all4, cluster_df, on=['pid'])

window_features = training_all4.groupby(['pid', 'label_date', 'cluster']).agg(
    avg_steps_mean=('avg_steps', 'mean'),
    avg_activebout_std=('avg_activebout', 'std'),
    sum_activebout_mean=('sum_activebout', 'mean'),
    sum_sed_count=('Number of sedentary bouts','sum'),
    avg_sed_duration=('Average sedentary bout duration', 'mean'),
    sum_sed_duration=('Total sedentary bout duration', 'sum'),
    avg_unlock_duration=('Average duration of all unlock episodes', 'mean'),
    max_unlock_duration=('Maximum duration of all unlock episodes', 'max'),
    unlock_count=('Number of unlock episodes', 'sum'),
    max_home_dist=('Maximum distance from home', 'max'),
    avg_home_time=('Time at home', 'mean'),
    circ_routine=('circadian routine', 'mean'),
    mean_sleep_duration=('mean_total_sleep', 'mean'),
    bedtime_variability=('bedtime_variability', 'mean'),
    waketime_variability=('waketime_variability', 'mean'),
    mean_efficiency=('mean_efficiency', 'mean'),
    mean_sleep_latency=('mean_sleep_latency', 'mean'),
    max_sleep_latency=('max_sleep_latency', 'max'),
    mean_bedtime=('mean_bedtime', 'mean'),
    mean_waketime=('mean_waketime', 'mean'),
    CESD_score=('CESD_9items_PRE', 'first'),
    stress_score=('PSS_10items_PRE', 'first'),
    social_score=('SocialFit_PRE', 'first'), receiving_emotonal= ('2waySSS_receiving_emotional_PRE', 'first'),
    giving_emotonal= ('2waySSS_giving_emotional_PRE', 'first'),
    giving_instrumental= ('2waySSS_giving_instrumental_PRE', 'first'),
    receiving_instrumental= ('2waySSS_receiving_instrumental_PRE', 'first'),
    reappraisal= ('ERQ_reappraisal_PRE', 'first'),
    suppression= ('ERQ_suppression_PRE', 'first'),
    BRS= ('BRS_PRE', 'first'),
    CHIPS= ('CHIPS_PRE', 'first'),
    PSS= ('PSS_10items_PRE','first'),
    STAIS= ('STAIS_PRE','first'),
    MAAS= ('MAAS_7items_PRE','first'),
    CESD= ('CESD_9items_PRE','first'),
    BDI2= ('BDI2_PRE','first'),
    BriefCope_adaptive= ('BriefCope_adaptive_PRE','first'),
    BriefCope_maladaptive= ('BriefCope_maladaptive_PRE','first'),
    GQ= ('GQ_PRE','first'),
    FSPWB= ('FSPWB_PRE','first'),
    EDS= ('EDS_PRE','first'),
    CEDH= ('CEDH_PRE','first'),
    BYAACQ= ('BYAACQ_PRE','first'),
    negative_affect_EMA=('negative_affect_EMA', lambda x: x.tail(7).mean()),
    phq4_anxiety_EMA=('phq4_anxiety_EMA', lambda x: x.tail(7).mean()),
    phq4_depression_EMA=('phq4_depression_EMA', lambda x: x.tail(7).mean()),
    pss4_EMA=('pss4_EMA', lambda x: x.tail(7).mean()),
    positive_affect_EMA=('positive_affect_EMA', lambda x: x.tail(7).mean()),
    ground_truth=('ground_truth', 'first')
).reset_index()

training_all4=training_all4.drop_duplicates(subset=['pid','date'])
training_all4

import pandas as pd
for col in training_all4.columns:
    if col not in ['pid', 'date','label_date','Unnamed: 0','label_date', 'n_days_data']:
        if pd.api.types.is_numeric_dtype(training_all4[col]):
            training_all4[col] = training_all4[col].fillna(training_all4[col].mean())

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
df = training_all4.copy()
behavioral_features = [
   'avg_steps', 'sum_activebout', 'avg_activebout',
       'Number of sedentary bouts', 'Average sedentary bout duration',
       'Total sedentary bout duration',
       'Average duration of all unlock episodes',
       'Maximum duration of all unlock episodes', 'Number of unlock episodes',
       'circadian routine', 'Time at home', 'Maximum distance from home', 'mean_total_sleep', 'std_total_sleep',
       'min_total_sleep', 'max_total_sleep', 'mean_efficiency',
       'std_efficiency', 'mean_sleep_latency', 'max_sleep_latency',
       'mean_bedtime', 'mean_waketime', 'bedtime_variability',
       'waketime_variability',
]

survey_features = ['SocialFit_PRE', '2waySSS_receiving_emotional_PRE',
       '2waySSS_giving_emotional_PRE', '2waySSS_giving_instrumental_PRE',
       '2waySSS_receiving_instrumental_PRE', 'ERQ_reappraisal_PRE',
       'ERQ_suppression_PRE', 'BRS_PRE', 'CHIPS_PRE', 'PSS_10items_PRE',
       'STAIS_PRE', 'MAAS_7items_PRE', 'CESD_9items_PRE', 'CESD_10items_PRE',
       'BFI10_extroversion_PRE', 'BFI10_agreeableness_PRE',
       'BFI10_conscientiousness_PRE', 'BFI10_neuroticism_PRE',
       'BFI10_openness_PRE', 'PSS_14items_PRE', 'STAI_PRE', 'MAAS_15items_PRE',
       'BDI2_PRE', 'BriefCope_adaptive_PRE', 'BriefCope_maladaptive_PRE',
       'GQ_PRE', 'FSPWB_PRE', 'EDS_PRE', 'CEDH_PRE', 'BYAACQ_PRE',
       'negative_affect_EMA', 'phq4_EMA', 'phq4_anxiety_EMA',
       'phq4_depression_EMA', 'pss4_EMA', 'positive_affect_EMA']

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
participant_summary = df.groupby(['pid', 'cluster']).agg({
    **{feat: ['mean', 'std'] for feat in behavioral_features},
    **{feat: 'first' for feat in survey_features},
    'ground_truth': 'first'
}).reset_index()
new_columns = []
for col in participant_summary.columns:
    if col[1] == 'first' and col[0] in survey_features:
        new_columns.append(col[0])
    elif col[0] == 'ground_truth' and col[1] == 'first':
        new_columns.append('ground_truth')
    else:
        new_columns.append('_'.join(col).strip('_'))
participant_summary.columns = new_columns

results = pd.DataFrame()
# p-values for multiple testing correction
p_values = []
for feat in behavioral_features + survey_features:
    col_name = f'{feat}_mean' if feat in behavioral_features else feat
    cluster0 = participant_summary[participant_summary['cluster'] == 0][col_name].dropna()
    cluster1 = participant_summary[participant_summary['cluster'] == 1][col_name].dropna()
    if len(cluster0) < 2 or len(cluster1) < 2:
        results.loc[feat, 'Cluster 0'] = "Insufficient data"
        results.loc[feat, 'Cluster 1'] = "Insufficient data"
        results.loc[feat, 'Effect Size (d)'] = np.nan
        p_values.append(np.nan)
        continue
    mean0, std0 = cluster0.mean(), cluster0.std()
    mean1, std1 = cluster1.mean(), cluster1.std()
    results.loc[feat, 'Cluster 0'] = f"{mean0:.2f} ± {std0:.2f}"
    results.loc[feat, 'Cluster 1'] = f"{mean1:.2f} ± {std1:.2f}"
    pooled_std = np.sqrt((std0**2 + std1**2)/2)
    if pooled_std == 0:
        d = np.nan
    else:
        d = (mean1 - mean0)/pooled_std
    results.loc[feat, 'Effect Size (d)'] = d
    _, p = stats.mannwhitneyu(cluster0, cluster1, alternative='two-sided')
    p_values.append(p)

reject, pvals_corrected, _, _ = multipletests(p_values, method='fdr_bh')
results['p-value'] = pvals_corrected
def format_pval(p):
    if pd.isna(p):
        return "NA"
    if p < 0.05: return "<0.005"
    if p < 0.001: return "<0.001"
    return f"{p:.3f}"
results['p-value'] = results['p-value'].apply(format_pval)
results['abs_effect'] = results['Effect Size (d)'].abs()
results = results.sort_values('abs_effect', ascending=False).drop('abs_effect', axis=1)
pd.set_option('display.max_rows', None)
display(results[['Cluster 0', 'Cluster 1', 'Effect Size (d)', 'Adjusted p-value']]
      .style.set_properties(**{'text-align': 'left', 'white-space': 'pre-wrap'})
      .set_table_styles([{'selector': 'th', 'props': [('text-align', 'center')]}])
      .format({'Effect Size (d)': "{:.2f}"}))

splot_data = results.copy()
plot_data['Effect Size (d)'] = pd.to_numeric(plot_data['Effect Size (d)'], errors='coerce')
plot_data['abs_effect'] = plot_data['Effect Size (d)'].abs()
plot_data = plot_data.sort_values('abs_effect', ascending=False)
top_features = plot_data.head(10).reset_index()
top_features = top_features.rename(columns={'index': 'feature'})
plt.figure(figsize=(10, 6))
sns.barplot(
    x='Effect Size (d)',
    y='feature',
    data=top_features,)

plt.axvline(0, color='black', linestyle='--')
plt.title(f'Top {10} Differentiating Features Between Clusters')
plt.xlabel("Cohen's d Effect Size")
plt.ylabel('Feature')
plt.show()

top_feature_names = top_features['feature'].head(10).tolist()
fig, axes = plt.subplots(2, 5, figsize=(20, 10))
fig.suptitle('Distribution of Top 10 Differentiating Features by Cluster', y=1.02, fontsize=16)
axes = axes.flatten()
for i, feat in enumerate(top_feature_names):
    col_name = f'{feat}_mean' if feat in behavioral_features else feat
    cluster0_data = participant_summary[participant_summary['cluster'] == 0][col_name].dropna()
    cluster1_data = participant_summary[participant_summary['cluster'] == 1][col_name].dropna()
    plot_data = pd.DataFrame({
        'Cluster 0': cluster0_data,
        'Cluster 1': cluster1_data
    })
    sns.violinplot(
        data=plot_data,
        palette={'Cluster 0': 'purple', 'Cluster 1': 'yellow'},
        ax=axes[i],
        inner='quartile',
        cut=0
    )
    axes[i].set_title(feat, fontsize=12)
    axes[i].set_xlabel('')
    axes[i].set_ylabel('Value')
    effect_size = top_features.loc[top_features['feature'] == feat, 'Effect Size (d)'].values[0]
plt.tight_layout()
plt.show()

unique_pids_per_cluster = training_all4.groupby('cluster')['pid'].nunique()
unique_pids_per_cluster